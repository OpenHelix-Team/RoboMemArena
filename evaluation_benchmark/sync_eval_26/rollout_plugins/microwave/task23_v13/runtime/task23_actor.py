from contextlib import AbstractContextManager
from dataclasses import asdict
import json,sys,time,traceback
from pathlib import Path
import numpy as np
from .online_control import ControlConfig, OnlineActor, run_fixed_horizon
from . import online_bindings
from .snapshot_record import SnapshotRecorder, model_record, snapshot_record, write_json_new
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
        elif event["event"] == "visual_registration":
            append(ep / "registration.jsonl", event)
        else:
            append(ep / "action_trace.jsonl", event)

    def before_action(public, action, step, prompt, mode, motion):
        ban.assert_clean()
        # Empty prompt is for image extraction only; OnlineActor never calls
        # VLA without an accepted model output. No task-description fallback.
        progress = planner.observe_public_action(public,action,prompt,motion)
        append(ep / "progress_memory.jsonl", dict(step=step,prompt=prompt,**progress))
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
