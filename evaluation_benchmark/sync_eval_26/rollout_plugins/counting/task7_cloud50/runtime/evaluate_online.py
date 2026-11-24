"""Observation-only episode driver. Scoring is a later, separate process."""
from contextlib import AbstractContextManager
from dataclasses import asdict
import faulthandler
import importlib
import hashlib
import json
import os
from pathlib import Path
import pwd
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.online_control import ControlConfig, OnlineActor, run_fixed_horizon
from runtime import online_bindings
from runtime.source_binding import verify_execution_source
from runtime.snapshot_record import (SnapshotRecorder, model_record,
                                     snapshot_record, write_json_new)


def append(path, value):
    def serial(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, default=serial, allow_nan=False) + "\n")


class ScoringCallBan(AbstractContextManager):
    """Observe forbidden calls without modifying any official scoring function."""
    def __init__(self, paths):
        self.paths = frozenset(str(Path(path).resolve()) for path in paths)
        self.violations = []
        self.hook = self._profile

    def assert_clean(self):
        if self.violations or sys.getprofile() is not self.hook:
            raise RuntimeError("Official scoring call or disabled actor sentinel detected")

    def _profile(self, frame, event, arg):
        if event == "call" and frame.f_code.co_filename in self.paths:
            violation = {"file": frame.f_code.co_filename, "name": frame.f_code.co_name,
                         "line": frame.f_code.co_firstlineno}
            self.violations.append(violation)
            raise RuntimeError("Official scoring function called during actor control: " + violation["name"])

    def __enter__(self):
        if sys.getprofile() is not None:
            raise RuntimeError("Refuse overlapping actor profiling hooks")
        sys.setprofile(self.hook)
        return self

    def __exit__(self, *exc):
        try:
            if exc[0] is None:
                self.assert_clean()
        finally:
            sys.setprofile(None)
        return False


def bound_json(reference):
    raw = Path(reference["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise RuntimeError("Bound JSON receipt changed: " + reference["path"])
    return json.loads(raw)


def validate_seed_ack(value, seed, episode_id):
    if (not isinstance(value, dict) or set(value) - {"campaign_seed", "campaign_episode", "policy_calls", "server_timing"}
            or type(value.get("campaign_seed")) is not int or value["campaign_seed"] != seed
            or value.get("campaign_episode") != episode_id
            or type(value.get("policy_calls")) is not int or value["policy_calls"] != 0
            or ("server_timing" in value and not isinstance(value["server_timing"], dict))):
        raise RuntimeError("Resident VLA sampling seed reset was not acknowledged")


def validate_service_metadata(value, expected):
    if not isinstance(expected, dict) or not expected or not isinstance(value, dict) or value.get("campaign_service") != expected:
        raise RuntimeError("Actual VLA handshake does not match the bound service identity")


def run_observation_episode(base, *, task_info, seed, out, client, planner, video,
                            provenance, config=ControlConfig(), frame_args,
                            expected_camera_shape=(480, 640, 3)):
    """Construct and reset one real env; recorder is a sink, never an actor input.

    Injected base/client/planner/video enable CPU contract checks without
    importing model or simulator libraries. Production fixes config to v2.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ep = out / f"task{task_info.task_id}" / "ep0"
    ep.mkdir(parents=True)
    task_id = task_info.task_id
    env = None
    complete = False
    blocked = {base.stage_eval.__file__, base.ec.__file__,
               str(Path(base.stage_eval.__file__).with_name("shared_pour_counter.py"))}
    ban = ScoringCallBan(blocked)
    started = time.monotonic()

    def emit(event):
        event = dict(event, wall_time=time.time())
        if event["event"] == "vlm_decision":
            append(ep / "accepted_prompts.jsonl", event)
            append(out / "accepted_prompts.jsonl", event)
        elif event["event"] == "policy_chunk":
            append(ep / "policy_trace.jsonl", event)
            if event["step"] % 25 == 0:
                print(json.dumps({"event": "control_progress", "task": task_id,
                    "step": event["step"], "mode": event["mode"], "prompt": event["prompt"]}), flush=True)
        else:
            append(ep / "action_trace.jsonl", event)

    def before_action(public, action, step, prompt, mode):
        ban.assert_clean()
        # Empty prompt is for image extraction only; OnlineActor never calls
        # VLA without an accepted model output. No task-description fallback.
        element = base.obs_to_pi_element(public, resize_size=256, prompt=prompt)
        video.write(element["observation/image"], element["observation/wrist_image"], step, prompt, mode)
        append(ep / "robot_feedback.jsonl", {"step": step, "prompt": prompt, "mode": mode,
               "action": action, **{name: value for name, value in public.items() if not name.endswith("_image")}})

    try:
        planner.reset_episode(instruction="", run_dir=ep, logger=None)
        if planner.default_subtask_prompt or planner._current_subtask:
            raise ValueError("Planner reset exposed a default task prompt")
        original_transform = online_bindings.frame_transform(base, frame_args)

        def transform(public):
            ban.assert_clean()
            for name in ("agentview_image", "robot0_eye_in_hand_image"):
                if public[name].shape != expected_camera_shape:
                    raise ValueError(f"Changed raw camera shape: {name}={public[name].shape}")
            result = original_transform(public)
            ban.assert_clean()
            return result

        def checked(function, *args):
            ban.assert_clean()
            result = function(*args)
            ban.assert_clean()
            return result

        actor = OnlineActor(task_info.primitive_labels,
            predict_raw=lambda *args: checked(planner.predict_raw, *args),
            infer_policy=lambda *args: checked(client.infer, *args),
            to_element=online_bindings.to_element(base), config=config)
        bddl = base.ec._resolve_bddl_path(task_id)
        env_cls = base.ec._get_env_class()
        base._seed_everywhere(seed)
        env = env_cls(bddl_file_name=str(bddl), camera_heights=480, camera_widths=640,
                      ignore_done=True, reward_shaping=True, control_freq=20, initialization_noise=None)
        env.seed(seed)
        raw = env.reset()
        from runtime.vlm_subprocess import VlmSubprocess
        if isinstance(planner, VlmSubprocess):
            planner.start()
        recorder = SnapshotRecorder(out / "capture", read_model=lambda: model_record(env.sim.model),
            read_snapshot=lambda: snapshot_record(env.sim.data), horizon=config.horizon,
            warmup=config.warmup, provenance=dict(provenance, task_id=task_id, seed=seed))
        with ban:
            result = run_fixed_horizon(raw, step_environment=env.step, actor=actor,
                frame_transform=transform, dummy_action=base.ec.LIBERO_DUMMY_ACTION,
                record=recorder, emit=emit, before_action=before_action)
        sealed = recorder.seal(result)
        # A closed physical outcome survives encoder/cleanup failure. The
        # parent still labels those attempts infrastructure-invalid and keeps
        # their offline outcome rather than discarding an observed failure.
        write_json_new(out / "control_complete.json", {"control": result, "capture": sealed,
                       "control_config": asdict(config), "seconds": time.monotonic() - started})
        videos = video.close(expected_frames=config.horizon)
        write_json_new(out / "video_complete.json", videos)
        complete = True
        return {"control": result, "capture": sealed, "videos": videos,
                "episode_dir": str(ep), "duration_sec": time.monotonic() - started}
    except BaseException as exc:
        append(out / "online_errors.jsonl", {"event": "invalid_attempt", "error": repr(exc),
                                             "traceback": traceback.format_exc()})
        raise
    finally:
        primary_error = sys.exc_info()[1]
        cleanup_errors = []
        for cleanup in ([video.abort] if not complete else []) + ([env.close] if env is not None else []):
            try:
                cleanup()
            except BaseException as exc:
                cleanup_errors.append(repr(exc))
        write_json_new(out / "online_invariants.json", {
            "official_scoring_calls": ban.violations, "blocked_sources": sorted(ban.paths),
            "guard": "Python call-profile sentinel; official functions not patched",
            "forward_gate": False, "no_regression": True, "gt_hold": False,
            "robot_pose_hold_implemented": False, "normal_completion": complete,
            "cleanup_errors": cleanup_errors})
        if cleanup_errors and primary_error is None:
            raise RuntimeError(f"Episode cleanup failed: {cleanup_errors}")


def configure_libero_paths(official_root):
    bench = Path(official_root).resolve() / "evaluation_benchmark"
    paths = [str(bench / "libero_fork"), str(bench / "libero_fork" / "libero")]
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    return bench


def load_base_without_cuda_import_conflict(official_root, mapping):
    """Cache LIBERO/robosuite with CUDA hidden before Torch is imported."""
    if {"torch", "jax", "jaxlib"}.intersection(sys.modules):
        raise RuntimeError("GPU libraries imported before renderer/CUDA binding")
    bench = configure_libero_paths(official_root)
    device = mapping["device"]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device["egl_index"])
    os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        module = importlib.import_module("libero.libero.envs")
        if not Path(module.__file__).resolve().is_relative_to(bench / "libero_fork"):
            raise RuntimeError("LIBERO module outside verified official snapshot")
        if {"torch", "jax", "jaxlib"}.intersection(sys.modules):
            raise RuntimeError("Renderer import unexpectedly initialized an ML runtime")
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    from runtime.evaluate import load_official
    return load_official(official_root)


def main():
    # The parent worker creates a committed, verified manifest and owns VLA.
    # No model path/clock/assistance overrides are accepted from CLI flags.
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest_raw = args.manifest.read_bytes()
    manifest = json.loads(manifest_raw)
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    user = pwd.getpwuid(os.getuid()).pw_name
    allowed_users = json.loads(os.environ["TASK7_ALLOWED_USERS_JSON"])
    if type(allowed_users) is not list or any(type(name) is not str or not name for name in allowed_users):
        raise ValueError("Expected TASK7_ALLOWED_USERS_JSON to contain Unix account names")
    if (manifest.get("schema") != "online-evaluation-run-v2" or user not in allowed_users
            or manifest["unix_user"] != user or manifest["slurm_job_id"] != os.environ.get("SLURM_JOB_ID")):
        raise RuntimeError("Require the validated own-account Slurm run manifest")
    execution = bound_json(manifest["execution_source"])
    if verify_execution_source(ROOT, manifest["producer_commit"]) != execution:
        raise RuntimeError("Actor is not executing its bound frozen source")
    protocol = json.loads((ROOT / "configs/online_protocol_v3.json").read_bytes())
    config = ControlConfig(**protocol["control"])
    if config != ControlConfig() or manifest["protocol"] != protocol:
        raise RuntimeError("Changed fixed online protocol")
    mapping = bound_json(manifest["gpu_mapping"])
    if (mapping["status"] != "PASS" or mapping["job_id"] != os.environ["SLURM_JOB_ID"]
            or mapping["user"] != user or mapping["step_id"] != os.environ.get("SLURM_STEP_ID")):
        raise RuntimeError("GPU mapping from another allocation/account")
    faulthandler.enable()
    # The intended Python's asynchronous timer crashes in the CPU RGB/sentinel
    # reproducer. Keep fatal-signal reporting and the independent wall watchdog.
    base = load_base_without_cuda_import_conflict(manifest["official_root"], mapping)
    task = base.load_task_infos(Path(manifest["task_config"]))[manifest["task_id"]]
    frame_args = base.BaseArgs()
    frame_args.vlm_input_profile = "fullvlm_256"
    frame_args.vlm_match_vla_preprocess = frame_args.vlm_use_openpi_camera_pose = False
    frame_args.vlm_match_training_jpeg_roundtrip = False
    frame_args.vlm_use_wrist = True
    frame_args.resize_size = 256
    base._apply_vlm_input_profile(frame_args)
    base._seed_everywhere(manifest["seed"])
    planner = None
    client = None
    video = None
    try:
        from runtime.model_inputs import InputReceipt, verify_vlm_inputs
        inputs = InputReceipt.from_dict(bound_json(manifest["vlm_inputs"]))
        if inputs["view_path"] != manifest["vlm_checkpoint"]:
            raise RuntimeError("VLM constructor must use the locked input view")
        from runtime.vlm_subprocess import VlmSubprocess
        planner = VlmSubprocess(args.manifest)
        verify_vlm_inputs(inputs)
        from runtime.provenance import snapshot_imports
        snapshot_imports("evaluator")
        client = base.StableWebsocketClientPolicy("127.0.0.1", manifest["port"],
            ping_interval=None, ping_timeout=None, close_timeout=30.0)
        server_metadata = client.get_server_metadata()
        validate_service_metadata(server_metadata, manifest["service_identity"])
        write_json_new(Path(manifest["run_dir"]) / "policy_handshake.json", server_metadata)
        seed_receipt = client.infer({"_campaign_seed": manifest["seed"], "_campaign_episode": manifest_sha})
        validate_seed_ack(seed_receipt, manifest["seed"], manifest_sha)
        write_json_new(Path(manifest["run_dir"]) / "policy_seed.json", seed_receipt)
        from runtime.rollout_video import VideoPair
        video = VideoPair(Path(manifest["run_dir"]) / "videos", **manifest["video_tools"])
        result = run_observation_episode(base, task_info=task, seed=manifest["seed"],
            out=Path(manifest["run_dir"]) / "online", client=client, planner=planner,
            video=video, config=config, frame_args=frame_args, provenance={
                "producer_commit": manifest["producer_commit"], "protocol": protocol["protocol"],
                "run_manifest_sha256": manifest_sha,
                "official_commit": manifest["official_commit"]})
        write_json_new(Path(manifest["run_dir"]) / "online_result.json", result)
    finally:
        try:
            if video is not None:
                video.abort()
        finally:
            try:
                if client is not None:
                    client._ws.close()
            finally:
                if planner is not None:
                    planner.close()


if __name__ == "__main__":
    main()
