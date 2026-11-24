"""Exact original-runner scoring parity on captured arrays, after actor closure.

The full original function AST is compiled unchanged, not imported as a module.
Policy, planner, blank-image and array-reader objects are scorer-I/O adapters,
NOT model, camera, action-execution or physics evidence. Recorded snapshots are
read-only scorer inputs; no environment is constructed or resimulated. Only
compact scores/counts/hashes escape this call, never arrays or replay buffers.
Like offline_score.load_official, use in a separate, nonconcurrent offline process.
"""
import ast
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import sys
import threading
import traceback
from types import SimpleNamespace

import numpy as np

from runtime import offline_score as score


SUMMARY_FIELDS = ("stage_score_pct", "stage_done", "goal_success")
DIAGNOSTIC_FIELDS = ("stage_success", "extra_pour_detected", "pour_1_step", "pour_2_step",
                     "extra_monitor_end_step", "failure_reason")
PARITY_FIELDS = SUMMARY_FIELDS + DIAGNOSTIC_FIELDS + ("scored_frames", "counters", "window", "inputs_sha256")
FUNCTION = "run_episode_async_stateful"


class ParityMismatch(AssertionError):
    def __init__(self, receipt):
        super().__init__("Original runner/offline scorer mismatch: " + ", ".join(receipt["differences"]))
        self.receipt = receipt


def _load_reference_runner(official_root, lock_path):
    root = Path(official_root).resolve()
    lock_path = Path(lock_path or Path(__file__).resolve().parents[1] / "locks/official_v2.json")
    lock_raw = lock_path.read_bytes()
    lock = json.loads(lock_raw)
    score.require(lock.get("commit") == score.OFFICIAL_COMMIT, "Wrong official commit")
    score.require(lock["files"].get(score.RUNNER_PATH) == score.RUNNER_SHA, "Changed official runner lock")
    original, sources = score.load_official(root, lock_path)
    score.require(lock_path.read_bytes() == lock_raw, "Official lock changed during loading")
    path = root / score.RUNNER_PATH
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    # Bind the exact bytes used for AST extraction to BOTH the lock and pin.
    score.require(digest == lock["files"][score.RUNNER_PATH] == score.RUNNER_SHA,
                  "Changed official runner source")
    tree = ast.parse(raw, filename=str(path))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == FUNCTION]
    score.require(len(nodes) == 1, "Need exactly one original runner function")
    node = nodes[0]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    image = np.frombuffer(b"\0\0\0", dtype=np.uint8).reshape(1, 1, 3)
    namespace = {"np": np, "deque": deque, "queue": queue, "threading": threading,
        "stage_eval": original, "ec": SimpleNamespace(LIBERO_DUMMY_ACTION=[0.] * 6 + [-1.]),
        "_extract_vlm_frame": lambda *args: (image, image),
        "obs_to_pi_element": lambda *args, **kwargs: {
            "observation/image": image, "observation/wrist_image": image}}
    exec(compile(module, str(path), "exec"), namespace)
    identity = {"official_commit": score.OFFICIAL_COMMIT, "official_root": str(root),
                "official_source_hashes": sources, "runner_path": str(path),
                "runner_sha256": digest, "function": FUNCTION,
                "function_ast_sha256": hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
                "lock_path": str(lock_path.resolve()), "lock_sha256": hashlib.sha256(lock_raw).hexdigest()}
    return namespace[FUNCTION], original, identity


def _run_reference(function, original, task, model, initial, rows):
    captured_model = score.capture_model(model, initial)

    class ArrayReader:
        """Scorer-I/O adapter: step only selects an already recorded snapshot."""
        def reset(self):
            self.calls = 0
            self.sim = score.Sim(captured_model, score.capture_data(initial))
            return {"robot0_eef_quat": np.array([0., 0., 0., 1.])}

        def step(self, action):
            self.calls += 1
            if self.calls <= 10:
                return {}, 0., False, {}
            row = rows[self.calls - 11]
            self.sim = score.Sim(captured_model, score.capture_data(row["snapshot"]))
            return score.observation_projection(row["obs"]), 0., row["native_done"], {}

    class PlannerAdapter:
        task_info = SimpleNamespace(task_id=task)
        default_subtask_prompt = "neutral scorer-I/O adapter, NOT model evidence"

        def infer_sync(self, *args):
            return self.default_subtask_prompt

    reader = ArrayReader()
    observed = {}
    def returned(frame, event, value):
        # Observe only the original function's return; never retain the frame,
        # locals, state arrays or counter objects, or change scoring predicates.
        if event == "return" and frame.f_code is function.__code__ and "state" in frame.f_locals:
            local = frame.f_locals
            observed["counters"] = score.counter_records(local["state"]) if local["state"] else []
            observed["window"] = {
                "monitor_start_state_idx": local["extra_monitor_start_state_idx"],
                "deadline_runner_t": local["extra_monitor_deadline_t"],
                "end_runner_t": local["t"], "monitor_complete": local["extra_monitor_complete"]}

    exceptions = []
    logger = SimpleNamespace(info=lambda *args, **kwargs: None,
                             exception=lambda *args, **kwargs: exceptions.append(traceback.format_exc()))
    previous_profile = sys.getprofile()
    score.require(previous_profile is None, "Run parity in an offline process without an active profile hook")
    try:
        sys.setprofile(returned)
        output = function(
            task_id=task, env=reader,
            client=SimpleNamespace(infer=lambda *args: {"actions": np.zeros((10, 7))}),
            planner=PlannerAdapter(), args=SimpleNamespace(n_recent=5, async_vlm=False, max_steps=len(rows),
                num_steps_wait=10, vlm_queue_size=1, vlm_interval=25, resize_size=256, replan_steps=5),
            stage_specs=original._task_specs(task), goal_monitor_dict={}, goal_check_override=None,
            vlm_camera_pose=None, logger=logger, fail_on_extra_pour=True,
            extra_pour_monitor_steps=30, post_goal_steps=200)
    finally:
        sys.setprofile(previous_profile)
    if exceptions:
        raise RuntimeError("Original runner scorer-I/O adapter failed: " + "; ".join(exceptions))
    score.require(set(observed) == {"counters", "window"}, "Missing original runner return-state observation")
    pct, stages, goal, diagnostics, replay, wrist = output
    result = dict(stage_score_pct=pct, stage_done=stages, goal_success=goal,
                  **{key: diagnostics[key] for key in DIAGNOSTIC_FIELDS},
                  scored_frames=reader.calls - 10,
                  main_replay_frames=len(replay), wrist_replay_frames=len(wrist), **observed)
    replay.clear()
    wrist.clear()
    return result


def _inputs_sha256(task, model, initial, rows):
    """Hash the canonical scorer projection, not capture files or model weights.

    Include ndarray dtype/shape/C-order bytes; dictionary ordering and list vs
    tuple do not affect identity. Ignore model provenance and unconsumed obs
    fields: the parent must separately bind its capture seal/provenance.
    """
    digest = hashlib.sha256(b"counting-runner-parity-inputs-v1\0")
    def block(raw):
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    def update(value):
        if isinstance(value, np.ndarray):
            block(b"array")
            block(json.dumps([value.dtype.str, list(value.shape)]).encode())
            block(value.tobytes(order="C"))
        elif isinstance(value, dict):
            block(b"dict")
            block(str(len(value)).encode())
            for key in sorted(value):
                update(key)
                update(value[key])
        elif isinstance(value, (tuple, list)):
            block(b"sequence")
            block(str(len(value)).encode())
            for item in value:
                update(item)
        else:
            block(b"scalar")
            block(json.dumps(value, allow_nan=False).encode())
    def snapshot(value):
        return {key: value[key] for key in ("schema", *score.CapturedData.__dataclass_fields__)}
    update([task, len(rows)])
    update({key: model[key] for key in ("schema", "jnt_qposadr",
            *(kind + suffix for kind in ("body", "site", "joint") for suffix in ("_names", "_name_to_id")))})
    update(snapshot(initial))
    for row in rows:
        update({key: row[key] for key in ("schema", "model_step", "runner_t", "native_done")})
        update(snapshot(row["snapshot"]))
        update(score.observation_projection(row["obs"]))
    return digest.hexdigest()


def compare_capture(task, model, initial, rows, official_root, lock_path=None):
    """Compare original full-runner scoring with offline_score.score_episode.

    Input schema and mandatory full-budget row validation are delegated to
    score_episode BEFORE running the original. Its budget is exactly len(rows).
    Return a JSON-safe receipt, or raise ParityMismatch carrying .receipt.
    Source/lock/input refusals propagate; original runner exceptions are fatal.
    A temporary return-only profile hook reads original counters/window locals;
    no active profile hook is allowed, and the prior hook is restored on exit.
    No seal/task/budget provenance is inferred: callers must verify the closed
    capture's provenance and predetermined horizon before calling this API.
    """
    started = datetime.now(timezone.utc).isoformat()
    score.require(type(task) is int and task in score.TASKS, "Unsupported counting task")
    score.require(len(rows) > 0, "Invalid fixed frame budget")
    inputs_sha256 = _inputs_sha256(task, model, initial, rows)
    offline = score.score_episode(task, model, initial, rows, max_steps=len(rows),
                                  official_root=official_root, lock_path=lock_path)
    compact = {key: offline[key] for key in PARITY_FIELDS if key in offline}
    pour_two = next((event for event in offline["stage_events"] if event["name"].endswith("_Pour_Two")), None)
    compact["window"] = {
        "monitor_start_state_idx": pour_two["state_step"] if pour_two else None,
        "deadline_runner_t": offline["pour_2_step"] + 30 if offline["pour_2_step"] is not None else None,
        "end_runner_t": offline["virtual_cutoff"]["runner_t"],
        "monitor_complete": offline["extra_monitor_end_step"] is not None}
    compact["inputs_sha256"] = inputs_sha256
    del offline  # Drop predicate traces before the second scoring pass.
    function, original, identity = _load_reference_runner(official_root, lock_path)
    reference = _run_reference(function, original, task, model, initial, rows)
    reference["inputs_sha256"] = _inputs_sha256(task, model, initial, rows)
    expected = {**compact, "main_replay_frames": compact.get("scored_frames"),
                "wrist_replay_frames": compact.get("scored_frames")}
    differences = {key: {"original": reference.get(key, "<missing>"), "offline": expected.get(key, "<missing>")}
                   for key in PARITY_FIELDS + ("main_replay_frames", "wrist_replay_frames")
                   if key not in reference or key not in expected or reference[key] != expected[key]}
    receipt = {"schema": "counting-runner-parity-v1", "status": "FAIL" if differences else "PASS",
               "task_id": task, "input_frames": len(rows), "started_at_utc": started,
               "ended_at_utc": datetime.now(timezone.utc).isoformat(), **identity,
               "offline_scorer_sha256": hashlib.sha256(Path(score.__file__).read_bytes()).hexdigest(),
               "inputs_sha256": inputs_sha256,
               "inputs_hash_scope": "counting-runner-parity-inputs-v1: full-budget scorer projection, not capture seal/provenance",
               "field_comparisons": {key: key not in differences
                                     for key in PARITY_FIELDS + ("main_replay_frames", "wrist_replay_frames")},
               "original": reference, "offline": compact, "differences": differences,
               "scope": "Captured-array scorer parity only; neutral policy/planner/image scorer-I/O adapters, NOT model evidence; no physics resimulation"}
    if differences:
        raise ParityMismatch(receipt)
    return receipt
