"""Fixed-clock control using only camera observations and robot feedback.

No simulator, scorer, model weights or GPU libraries are imported here. The
environment driver owns recording; the actor never receives that capability.
"""
from collections import deque
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .demo_tracking import DemoTracker
from .guard import normalize, parse_vlm_prompt


@dataclass(frozen=True)
class PromptDecision:
    raw_output: str
    raw_prompt: str
    prompt: str
    accepted: bool
    reason: str


class VlmOrderGuard:
    def __init__(self, labels):
        self.labels = tuple(normalize(label) for label in labels)
        if not self.labels or any(not label for label in self.labels) or len(set(self.labels)) != len(self.labels):
            raise ValueError("Expected nonempty unique primitive labels")
        self.prompt = ""
        self.highest_order = -1

    def decide(self, raw_output):
        if not isinstance(raw_output, str):
            raise TypeError("Expected raw VLM text")
        raw_prompt, error = parse_vlm_prompt(raw_output)
        normalized = normalize(raw_prompt)
        if not error and normalized not in self.labels:
            error = "unknown_primitive"
        if not error:
            order = self.labels.index(normalized)
            if order < self.highest_order:
                error = "prompt_regression"
            else:
                self.prompt = raw_prompt
                self.highest_order = order
        return PromptDecision(raw_output, raw_prompt, self.prompt, not error, error or "accepted")


PUBLIC_REQUIRED = {
    "agentview_image": None,
    "robot0_eye_in_hand_image": None,
    "robot0_eef_pos": (3,),
    "robot0_eef_quat": (4,),
    "robot0_gripper_qpos": (2,),
}
PUBLIC_OPTIONAL = ("robot0_joint_pos", "robot0_joint_vel", "robot0_gripper_qvel")


def public_observation(raw):
    """Copy an explicit allowlist; never inspect unrelated observation values."""
    result = {}
    for name, shape in PUBLIC_REQUIRED.items():
        if name not in raw or raw[name] is None:
            raise ValueError(f"Missing required camera/robot feedback: {name}")
        value = np.array(raw[name], copy=True)
        if shape is None:
            if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3 or min(value.shape[:2]) < 1:
                raise ValueError(f"Expected HWC uint8 RGB: {name}")
        elif value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
            raise ValueError(f"Invalid robot feedback: {name}")
        result[name] = np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
    for name in PUBLIC_OPTIONAL:
        if name in raw and raw[name] is not None:
            value = np.array(raw[name], copy=True)
            if value.ndim != 1 or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError(f"Invalid optional robot feedback: {name}")
            result[name] = np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
    return MappingProxyType(result)


@dataclass(frozen=True)
class ControlConfig:
    horizon: int = 2500
    prefix: int = 5
    vlm_interval: int = 25
    recent_frames: int = 5
    warmup: int = 10
    reuse_returned_actions: bool = False

    def __post_init__(self):
        if type(self.reuse_returned_actions) is not bool:
            raise ValueError("reuse_returned_actions must be a boolean")
        values = (self.horizon, self.prefix, self.vlm_interval, self.recent_frames, self.warmup)
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("Control dimensions must be positive integers")
        if self.warmup < self.recent_frames or self.vlm_interval % self.prefix:
            raise ValueError("Warmup must fill history and VLM clock must align with prefixes")
        if self.reuse_returned_actions and self.prefix != 5:
            raise ValueError("Returned10 tail reuse requires scheduled prefixes of 5")


@dataclass(frozen=True)
class ActionBatch:
    actions: np.ndarray
    prompt: str
    mode: str
    decision: PromptDecision | None
    source_call_index: int | None = None
    source_action_offset: int | None = None
    returned_actions: np.ndarray | None = None


class OnlineActor:
    """One episode; callbacks receive only public inputs, never env or recorder."""
    def __init__(self, labels, *, predict_raw, infer_policy, to_element, config=ControlConfig()):
        self.guard = VlmOrderGuard(labels)
        self.predict_raw = predict_raw
        self.infer_policy = infer_policy
        self.to_element = to_element
        self.config = config
        self.cursor = 0
        self._tail = None
        self._policy_calls = 0

    def plan(self, step, observation, frames):
        if type(step) is not int or step != self.cursor or step >= self.config.horizon:
            raise ValueError("Unexpected action-clock position")
        if len(frames) != self.config.recent_frames:
            raise ValueError("Incomplete recent camera history")
        decision = None
        if step % self.config.vlm_interval == 0:
            context = [(main.copy(), hand.copy()) for main, hand in frames]
            previous_prompt = self.guard.prompt
            decision = self.guard.decide(self.predict_raw(step, context))
            if self.guard.prompt != previous_prompt:
                self._tail = None
        length = min(self.config.prefix, self.config.horizon - step)
        source_call_index = source_action_offset = returned_actions = None
        if not self.guard.prompt:
            actions = np.zeros((length, 7), dtype=np.float32)
            mode = "initial_wait"
        elif self.config.reuse_returned_actions and self._tail is not None:
            returned, source_call_index = self._tail
            self._tail = None
            source_action_offset = 5
            actions = returned[5:5 + length].copy()
            mode = "cached_policy"
        else:
            element = self.to_element(observation, self.guard.prompt)
            if element.get("prompt") != self.guard.prompt:
                raise ValueError("Policy element did not preserve the raw accepted VLM prompt")
            result = self.infer_policy(element)
            actions = np.asarray(result["actions"])
            if self.config.reuse_returned_actions and actions.shape != (10, 7):
                raise ValueError("Tail reuse requires an exact returned10x7 policy chunk")
            if (actions.ndim != 2 or actions.shape[1] != 7 or actions.shape[0] < length
                    or actions.dtype.kind not in "fiu" or not np.isfinite(actions).all()):
                raise ValueError("Invalid or short policy action chunk")
            if self.config.reuse_returned_actions:
                self._policy_calls += 1
                source_call_index, source_action_offset = self._policy_calls, 0
                returned_actions = actions.copy()
                returned_actions.setflags(write=False)
                self._tail = (returned_actions, source_call_index)
            actions = actions[:length].copy()
            mode = "policy"
        actions.setflags(write=False)
        self.cursor += length
        return ActionBatch(actions, self.guard.prompt, mode, decision,
                           source_call_index, source_action_offset, returned_actions)


def run_fixed_horizon(initial_raw, *, step_environment, actor, frame_transform,
                      dummy_action, record, emit, before_action):
    """Drive fixed physics calls; record() is write-only and its return is ignored.

    The caller creates/resets/seeds the environment once before entering here.
    Reward, native done and info never reach actor or affect this loop. A failed
    step, capture or model callback propagates, leaving an invalid partial run.
    """
    config = actor.config
    if actor.cursor:
        raise ValueError("An actor instance cannot be reused across episodes")
    raw = initial_raw
    history = deque(maxlen=config.recent_frames)

    def observe(value):
        public = public_observation(value)
        main, wrist = frame_transform(public)
        if main is None or wrist is None:
            raise ValueError("Both processed camera frames are required")
        history.append((np.array(main, copy=True), np.array(wrist, copy=True)))
        return public

    dummy = np.asarray(dummy_action)
    if dummy.shape != (7,) or dummy.dtype.kind not in "fiu" or not np.isfinite(dummy).all():
        raise ValueError("Invalid official warmup action")
    for index in range(config.warmup):
        raw, _, native_done, _ = step_environment(dummy.tolist())
        public = observe(raw)
        record(phase="warmup", model_step=None, runner_t=index + 1,
               observation=raw, action=dummy.copy(), native_done=native_done)
    record(phase="initial", model_step=0, runner_t=config.warmup,
           observation=raw, action=None, native_done=None)

    step = 0
    tracker = DemoTracker()
    while step < config.horizon:
        batch = actor.plan(step, public, list(history))
        if batch.decision is not None:
            emit({"event": "vlm_decision", "step": step, **vars(batch.decision)})
        evidence = {}
        if config.reuse_returned_actions:
            evidence = {"source_call_index": batch.source_call_index,
                        "source_action_offset": batch.source_action_offset}
            if batch.returned_actions is not None:
                evidence.update(returned_actions=batch.returned_actions.copy(),
                                returned_actions_dtype=batch.returned_actions.dtype.str)
        emit({"event": "policy_chunk", "step": step, "mode": batch.mode,
              "prompt": batch.prompt, "prefix_length": len(batch.actions),
              "actions": batch.actions.copy(), **evidence})
        for offset, action in enumerate(batch.actions):
            action,registration=tracker.apply(step,batch.prompt,public,action,actor.to_element)
            source='demonstration_tracker' if tracker.label else batch.mode
            if registration is not None:
                emit(dict(event='visual_registration',step=step,**registration))
            motion=None
            if tracker.label:
                index=min(step-tracker.start,len(tracker.pos)-1)
                motion=dict(index=index,length=len(tracker.pos),at_end=index==len(tracker.pos)-1,
                            released=bool(np.any(tracker.actions[:index+1,-1]<0)) if tracker.label.startswith('place_') else False)
            before_action(public, action.copy(), step, batch.prompt, source, motion)
            raw, _, native_done, _ = step_environment(action.tolist())
            public = observe(raw)
            step += 1
            record(phase="action", model_step=step, runner_t=config.warmup + step,
                   observation=raw, action=action.copy(), native_done=native_done)
            action_evidence = {}
            if config.reuse_returned_actions:
                action_evidence = {"source_call_index": batch.source_call_index,
                                   "source_action_offset": (None if batch.source_action_offset is None
                                                            else batch.source_action_offset + offset)}
            emit({"event": "action", "step": step, "mode": source,
                  "prompt": batch.prompt, "offset": offset, "action": action.copy(),
                  **action_evidence})
    return {"control_complete": True, "model_actions": step,
            "warmup_actions": config.warmup, "last_prompt": actor.guard.prompt,
            "protocol": "no-online-truth-no-forward-gate-v2"}
