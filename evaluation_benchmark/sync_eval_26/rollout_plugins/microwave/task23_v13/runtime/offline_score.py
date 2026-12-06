"""Offline official scoring of captured arrays, never an environment or replay.

API: score_episode(task_id, model, initial, frames, max_steps=2500,
                   official_root=..., lock_path=None).
See MODEL_SCHEMA, SNAPSHOT_SCHEMA and FRAME_SCHEMA below. ``initial`` is the
post-ten-warmup snapshot. Frames contain schema, model_step (1-based), runner_t
(10 + model_step), snapshot, obs and native_done. All budget rows are mandatory,
including rows after the official virtual cutoff. Capture after the original
pre-scoring frame extraction, not before it. No state reconstruction is done.
"""

from collections import namedtuple
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from types import MappingProxyType, ModuleType

import numpy as np


MODEL_SCHEMA = "counting-captured-model-v1"
SNAPSHOT_SCHEMA = "counting-captured-snapshot-v1"
FRAME_SCHEMA = "counting-captured-frame-v1"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_MODULES = ("policy_adapter", "eval_common", "shared_pour_counter", "task2_26_reference_stage")
RUNNER_PATH = "evaluation_benchmark/async_vlm26_reference/eval_fullvlm26_async_vlm_vla.py"
TASKS = {6, 7, 8, 9, 10, 15, 16, 22}
Sim = namedtuple("CapturedSim", "model data")
Env = namedtuple("CapturedEnv", "sim")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve_official_protocol(lock_path=None):
    """Use campaign authority by default; explicit locks may select retained history."""
    explicit = lock_path is not None
    if not explicit:
        cfg = json.loads((ROOT / "campaign.json").read_bytes())
        lock_path = ROOT / cfg["official_lock"]
    path = Path(lock_path).resolve()
    raw = path.read_bytes()
    lock = json.loads(raw)
    commit = lock.get("commit")
    require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit), "Wrong official commit")
    if explicit:
        # A copied historical lock is allowed, but editing its claims cannot
        # authorize a new protocol or jointly rewritten source and hashes.
        retained = [json.loads(p.read_bytes()) for p in sorted((ROOT / "locks").glob("official*.json"))]
        candidates = [item for item in retained if item.get("commit") == commit]
        require(candidates, "Wrong official commit: no retained protocol")
        require(any(item.get("files", {}).get(RUNNER_PATH) == lock.get("files", {}).get(RUNNER_PATH)
                    for item in candidates), "Changed official runner lock")
        require(any(item.get("files") == lock.get("files") for item in candidates), "Changed official lock")
    else:
        require(commit == cfg["official_commit"], "Wrong official commit: campaign/lock mismatch")
    files = lock.get("files")
    require(isinstance(files, dict), "Changed official lock: missing files")
    required = [f"evaluation_benchmark/scripts/{name}.py" for name in SOURCE_MODULES] + [RUNNER_PATH]
    expected = {}
    for relative in required:
        digest = files.get(relative)
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
                "Changed official lock: " + relative)
        expected[relative] = digest
    require(path.read_bytes() == raw, "Official lock changed during loading")
    return {"commit": commit, "lock_path": path, "lock_raw": raw, "files": expected}


# Compatibility names describe the configured default only, never explicit history.
_default_protocol = resolve_official_protocol()
OFFICIAL_COMMIT = _default_protocol["commit"]
SOURCE_HASHES = {name: _default_protocol["files"][f"evaluation_benchmark/scripts/{name}.py"]
                 for name in SOURCE_MODULES}
RUNNER_SHA = _default_protocol["files"][RUNNER_PATH]
del _default_protocol


def load_official(official_root, lock_path=None):
    """Load verified original bytes; do not import the async evaluator or envs.

    Official absolute imports need their original names during loading. Restore
    both sys.modules and sys.path afterwards; returned functions retain their
    private module globals. This loader is for a separate offline process, not
    concurrent use with an actor.
    """
    root = Path(official_root).resolve()
    protocol = resolve_official_protocol(lock_path)
    expected = protocol["files"]
    raw = {}
    for relative, digest in expected.items():
        raw[relative] = (root / relative).read_bytes()
        require(hashlib.sha256(raw[relative]).hexdigest() == digest, "Changed official source: " + relative)
    require(protocol["lock_path"].read_bytes() == protocol["lock_raw"], "Official lock changed during loading")
    previous = {name: sys.modules.get(name) for name in SOURCE_MODULES}
    path_before = sys.path[:]
    modules = {}
    try:
        for name in SOURCE_MODULES:
            relative = f"evaluation_benchmark/scripts/{name}.py"
            module = ModuleType(name)
            module.__file__ = str(root / relative)
            sys.modules[name] = module
            exec(compile(raw[relative], module.__file__, "exec"), module.__dict__)
            modules[name] = module
    finally:
        sys.path[:] = path_before
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    require(protocol["lock_path"].read_bytes() == protocol["lock_raw"], "Official lock changed during loading")
    return modules["task2_26_reference_stage"], expected


def readonly_array(value, shape, name, *, integer=False):
    require(isinstance(value, np.ndarray), "Need lossless ndarray: " + name)
    require(value.shape == shape, "Wrong shape: " + name)
    require(value.dtype.kind in ("iu" if integer else "f"), "Wrong dtype: " + name)
    require(np.isfinite(value).all(), "Nonfinite array: " + name)
    # Bytes-backed copies cannot be made writeable again via setflags().
    return np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(shape)


@dataclass(frozen=True)
class CapturedModel:
    body_names: tuple
    site_names: tuple
    joint_names: tuple
    body_name_to_id: object
    site_name_to_id: object
    joint_name_to_id: object
    jnt_qposadr: np.ndarray

    def body_name2id(self, name):
        return self.body_name_to_id[name]

    def site_name2id(self, name):
        return self.site_name_to_id[name]

    def joint_name2id(self, name):
        return self.joint_name_to_id[name]


@dataclass(frozen=True)
class CapturedData:
    body_xpos: np.ndarray
    body_xmat: np.ndarray
    site_xpos: np.ndarray
    site_xmat: np.ndarray
    qpos: np.ndarray


def capture_model(model, initial):
    require(model.get("schema") == MODEL_SCHEMA, "Missing/wrong model schema")
    require(initial.get("schema") == SNAPSHOT_SCHEMA, "Missing/wrong initial schema")
    sizes = [initial["body_xpos"].shape[0], initial["site_xpos"].shape[0], len(model["jnt_qposadr"])]
    names, maps = [], []
    for kind, size in zip(("body", "site", "joint"), sizes):
        seq = tuple(model[kind + "_names"])
        require(all(x is None or isinstance(x, str) for x in seq) and len(seq) <= size,
                "Invalid original name sequence: " + kind)
        present = [x for x in seq if x is not None]
        mapping = dict(model[kind + "_name_to_id"])
        require(len(present) == len(set(present)) and set(mapping) == set(present),
                "Incomplete/duplicate name map: " + kind)
        require(all(type(i) is int and 0 <= i < size for i in mapping.values())
                and len(set(mapping.values())) == len(mapping), "Invalid native ID map: " + kind)
        names.append(seq)
        maps.append(MappingProxyType(mapping))
    adr = readonly_array(model["jnt_qposadr"], (sizes[2],), "jnt_qposadr", integer=True)
    require(((adr >= 0) & (adr < len(initial["qpos"]))).all(), "Invalid joint qpos address")
    return CapturedModel(*names, *maps, adr)


def capture_data(snapshot, shapes=None):
    require(snapshot.get("schema") == SNAPSHOT_SCHEMA, "Missing/wrong snapshot schema")
    if shapes is None:
        shapes = ((len(snapshot["body_xpos"]), 3), (len(snapshot["body_xpos"]), 9),
                  (len(snapshot["site_xpos"]), 3), (len(snapshot["site_xpos"]), 9), (len(snapshot["qpos"]),))
    values = [readonly_array(snapshot[name], shape, name)
              for name, shape in zip(CapturedData.__dataclass_fields__, shapes)]
    return CapturedData(*values)


def observation_projection(obs):
    if not isinstance(obs, dict):
        return None  # Original _update_state distinguishes dict vs non-dict only.
    if "robot0_eef_quat" not in obs:
        return {}
    quat = obs["robot0_eef_quat"]
    if quat is None:
        return {"robot0_eef_quat": None}
    quat = readonly_array(quat, (4,), "robot0_eef_quat")
    require(np.linalg.norm(quat) > 0, "Zero observation quaternion")
    return {"robot0_eef_quat": quat}


def require_name(model, kind, name):
    mapping = getattr(model, kind + "_name_to_id")
    require(name in mapping or name + "_main" in mapping, "Missing required native name: " + name)


def validate_task(task_id, model, initial_env, official):
    source, kind, target = official._counting_pour_target(task_id)
    require_name(model, "body", source)
    require_name(model, kind, target)
    if task_id in {8, 9, 15}:
        require_name(model, "body", "chocolate_pudding_1" if task_id == 8 else "butter_1")
        require_name(model, "body", "frypan_1")
    if task_id == 22:
        require_name(model, "site", "microwave_1_heating_region")
        require(official._microwave_joint_angle(initial_env) is not None
                or official._calc_microwave_handle_pos(initial_env) is not None,
                "Missing Task22 microwave joint and anchor")


def counter_records(state):
    records = []
    for key, counter in state["shared_pour_counters"].items():
        records.append(dict(key=list(key), event_count=counter.event_count, available=counter.available,
                            enter_run=counter.enter_run, return_run=counter.return_run,
                            reference_rotation=None if counter.reference_rotation is None else counter.reference_rotation.tolist(),
                            events=[dict(event) for event in counter.events]))
    return records


def score_episode(task_id, model, initial, frames, *, max_steps=2500, official_root, lock_path=None):
    """Validate complete capture first; score the original runner's virtual prefix.

    Model/snapshot schemas are defined above; floats must be lossless ndarrays.
    obs may be an exact quaternion-only projection of the returned observation.
    This function must run after actor closure, with no output channel to actor.
    """
    require(type(task_id) is int and task_id in TASKS, "Unsupported counting task")
    require(type(max_steps) is int and max_steps > 0, "Invalid fixed frame budget")
    require(len(frames) == max_steps, "Missing/extra captured budget frames")
    protocol = resolve_official_protocol(lock_path)
    official, sources = load_official(official_root, protocol["lock_path"])
    require(protocol["lock_path"].read_bytes() == protocol["lock_raw"], "Official lock changed during loading")
    data = capture_data(initial)
    model = capture_model(model, initial)
    initial_env = Env(Sim(model, data))
    validate_task(task_id, model, initial_env, official)
    shapes = tuple(getattr(data, name).shape for name in CapturedData.__dataclass_fields__)
    captured = []
    for index, frame in enumerate(frames, 1):
        require(frame.get("schema") == FRAME_SCHEMA, "Missing/wrong frame schema")
        require(type(frame["model_step"]) is int and frame["model_step"] == index
                and type(frame["runner_t"]) is int and frame["runner_t"] == 10 + index,
                "Noncontiguous capture/runner clock")
        require(type(frame["native_done"]) is bool, "Missing/invalid native_done")
        captured.append((capture_data(frame["snapshot"], shapes), observation_projection(frame["obs"]), frame["native_done"]))
    state = official._build_initial_state(initial_env)
    specs = official._task_specs(task_id)
    stage_done = {spec.name: False for spec in specs}
    extra_check = official._extra_pour_check(task_id)
    stage_index, stage_start = 0, state["step_idx"]
    pour_one = pour_two = monitor_start = deadline = None
    extra = False
    events, trace = [], []
    stop_reason = "horizon"
    for index, (data, obs, done) in enumerate(captured, 1):
        env = Env(Sim(model, data))
        official._update_state(obs, state)
        t = 10 + index
        row = dict(model_step=index, runner_t=t, state_step=int(state["step_idx"]),
                   stage_index=stage_index, stage_completed=False, extra_checked=False)
        if stage_index < len(specs):
            spec = specs[stage_index]
            if spec.check_fn(env, state, stage_start):
                stage_done[spec.name] = True
                row["stage_completed"] = True
                events.append(dict(name=spec.name, index=stage_index, runner_t=t,
                                   model_step=index, state_step=int(state["step_idx"])))
                if spec.name.endswith("_Pour_One"):
                    pour_one = t
                elif spec.name.endswith("_Pour_Two"):
                    pour_two = t
                    monitor_start, deadline = int(state["step_idx"]), t + 30
                stage_index += 1
                stage_start = state["step_idx"]
        if pour_two is not None and pour_two < t and (task_id == 22 or t <= deadline):
            row["extra_checked"] = True
            extra = bool(extra_check(env, state, monitor_start))
        row["counters"] = counter_records(state)
        trace.append(row)
        if extra:
            stop_reason = "extra_pour"
            break
        if official._stage_success_from_stage_done(task_id, stage_done) and deadline is not None and t >= deadline:
            stop_reason = "required_stages_and_monitor"
            break
        if done:
            stop_reason = "native_done"
            break
    required = official._stage_success_from_stage_done(task_id, stage_done)
    monitor_complete = deadline is not None and t >= deadline
    success = required and monitor_complete and not extra
    failure = "extra_pour" if extra else "incomplete_stage" if not required else "monitor_incomplete" if not monitor_complete else None
    return dict(schema="counting-offline-score-v1", task_id=task_id, official_commit=protocol["commit"],
                official_source_hashes=sources, input_frames=max_steps, scored_frames=index,
                ignored_after_virtual_cutoff=max_steps-index, stage_score_pct=official._stage_score_pct(task_id, stage_done),
                stage_done=stage_done, stage_success=bool(success), goal_success=bool(success),
                extra_pour_detected=extra, failure_reason=failure, pour_1_step=pour_one, pour_2_step=pour_two,
                extra_monitor_end_step=deadline if monitor_complete else None,
                virtual_cutoff=dict(runner_t=t, model_step=index, reason=stop_reason),
                stage_events=events, predicate_trace=trace, counters=counter_records(state),
                scope="Captured-array scoring only; real runtime capture parity requires independent validation.")
