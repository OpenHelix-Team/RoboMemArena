"""VLM-origin prompt gating; this module never evaluates physical success."""

from dataclasses import dataclass
import json


def normalize(prompt):
    return " ".join(prompt.lower().replace("_", " ").split())


def parse_vlm_prompt(text):
    """Accept structured model output, never a planner's fallback description."""
    value = text.strip()
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[1].strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            return "", "invalid_json"
        value = "\n".join(lines[1:-1])
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):
        return "", "invalid_json"
    if not isinstance(payload, dict):
        return "", "invalid_json"
    prompt = payload.get("current_primitive", payload.get("current_subtask"))
    if not isinstance(prompt, str) or not prompt.strip():
        return "", "empty_primitive"
    return prompt, ""


@dataclass(frozen=True)
class Decision:
    raw_prompt: str
    prompt: str
    accepted: bool
    reason: str
    stage_count: int


class PromptGuard:
    # Values are completed official stages required before each configured label.
    REQUIREMENTS = {
        6: (0, 1, 2, 3),
        7: (0, 1, 2, 3),
        8: (0, 0, 1, 2, 3, 4), 9: (0, 0, 1, 2, 3, 4),
        10: (0, 1, 2, 3), 15: (0, 0, 1, 2, 3, 4),
        16: (0, 1, 2, 3), 22: (0, 1, 2, 3, 4, 5, 5, 6),
    }

    def __init__(self, task_id, primitive_labels, *, interval=25,
                 no_regression=True, stage_trigger=True, end_hold=True):
        self.task_id = int(task_id)
        requirements = self.REQUIREMENTS.get(self.task_id)
        labels = [normalize(label) for label in primitive_labels]
        if requirements is None or len(labels) != len(requirements) or len(set(labels)) != len(labels):
            raise ValueError(f"Unsupported primitive contract for task {task_id}: {labels}")
        if interval < 1:
            raise ValueError("VLM_INTERVAL must be positive")
        self.labels = labels
        self.requirements = dict(zip(labels, requirements))
        self.interval = interval
        self.no_regression = no_regression
        self.stage_trigger = stage_trigger
        self.end_hold = end_hold
        self.reset()

    def reset(self):
        self.prompt = ""
        self.highest_order = -1
        self.stage_count = 0
        self.stages = []
        self.pour_two_done = False
        self.last_inference = None
        self.force_next = False

    def poll_reason(self, step):
        if self.last_inference is None:
            return "initial"
        if self.force_next:
            return "stage"
        if step - self.last_inference >= self.interval:
            return "interval"
        return ""

    def mark_inferred(self, step):
        self.last_inference = step
        self.force_next = False

    def observe_stage(self, index, name):
        if name not in self.stages:
            self.stages.append(name)
            self.stage_count = max(self.stage_count, index + 1)
            self.pour_two_done |= name.endswith("_Pour_Two")
            self.force_next |= self.stage_trigger

    @property
    def holding(self):
        return self.end_hold and self.task_id != 22 and self.pour_two_done

    def decide(self, raw_prompt, error=""):
        normalized = normalize(raw_prompt)
        reason = error
        if not reason and normalized not in self.requirements:
            reason = "unknown_primitive"
        if not reason and self.stage_count < self.requirements[normalized]:
            reason = "required_stage_incomplete"
        if not reason and self.no_regression and self.labels.index(normalized) < self.highest_order:
            reason = "prompt_regression"
        if not reason:
            # Preserve the exact model string, not a mapped/canonical label.
            self.prompt = raw_prompt
            self.highest_order = max(self.highest_order, self.labels.index(normalized))
        return Decision(raw_prompt, self.prompt, not reason, reason or "accepted", self.stage_count)
