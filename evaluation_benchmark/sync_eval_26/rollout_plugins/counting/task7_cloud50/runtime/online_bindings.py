"""Observation-only adapters for the frozen official synchronous planner.

The caller verifies/loads the official module and model locks. This module does
not import that runtime, create an environment, or schedule VLM calls; OnlineActor
owns the fixed 2500-action/25-action clock. No end-hold is implemented here.
"""
from copy import deepcopy
import json
from pathlib import Path
from threading import Lock

from . import prompt_profiles as pp


_PARSER_LOCK = Lock()
_CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
_PROPRIO = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def _json_metadata(directory, name):
    path = directory / name
    if not path.is_file():
        raise ValueError(f"Missing frozen processor metadata: {name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected frozen processor metadata object: {name}")
    return value


def _validate_processor_metadata(directory):
    """Check the packed Qwen3 layout in the frozen locks, never open weights."""
    if _json_metadata(directory, "config.json").get("model_type") != "qwen3_vl":
        raise ValueError("Frozen processor requires the approved qwen3_vl model type")
    processor = _json_metadata(directory, "processor_config.json")
    if processor.get("processor_class") != "Qwen3VLProcessor":
        raise ValueError("Frozen processor must be Qwen3VLProcessor")
    # Transformers stores sub-processors in processor_config.json; the old
    # official copy-file list is not a list of required processor assets.
    for name in ("image_processor", "video_processor"):
        component = processor.get(name)
        kind = component.get(name + "_type") if isinstance(component, dict) else None
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"Missing frozen processor object/type: {name}")
    tokenizer = _json_metadata(directory, "tokenizer_config.json").get("tokenizer_class")
    if not isinstance(tokenizer, str) or not tokenizer.strip() or not (directory / "tokenizer.json").is_file():
        raise ValueError("Missing frozen processor tokenizer assets")
    # ProcessorMixin.get_processor_dict prefers legacy JSON when both exist.
    if (directory / "chat_template.json").is_file():
        template = _json_metadata(directory, "chat_template.json").get("chat_template")
    elif (directory / "chat_template.jinja").is_file():
        template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
    else:
        raise ValueError("Missing frozen processor chat template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Invalid frozen processor chat template")


def build_planner(base, *, task_info, model_dir, processor_dir, device, contract=None, logger=None):
    """Build the official planner; use .predict_raw and reset_episode per episode.

    Only processor metadata structure is checked here. Full model/processor byte
    verification and immutable-source verification remain submission preflights.
    """
    model = Path(model_dir).resolve(strict=True)
    processor = Path(processor_dir).resolve(strict=True)
    if not model.is_dir() or processor != model:
        raise ValueError("Frozen model and processor must use the same complete directory")
    # Equal paths make src == dst in the official constructor: copying cannot
    # occur, whether optional split processor files exist or not.
    _validate_processor_metadata(model)
    contract = deepcopy(pp.load_contract() if contract is None else contract)
    profile = pp.profile_record(contract, task_info.task_id)
    official = base.FullVlm26MemoryPlanner
    namespace = official.infer_sync.__globals__
    original_parse = base._parse_output_no_mapping
    if namespace.get("_parse_output_no_mapping") is not original_parse:
        raise ValueError("Planner parser does not belong to the supplied official module")

    class Planner(official):
        def set_task_info(self, task_info):
            identity = pp.profile_record(contract, task_info.task_id)
            super().set_task_info(task_info)
            self.system_prompt = contract["profiles"][identity["prompt_profile"]]["system"]
            self.default_subtask_prompt = self._current_subtask = ""

        def reset_episode(self, instruction="", run_dir=None, logger=None):
            result = super().reset_episode(instruction=instruction, run_dir=run_dir, logger=logger)
            self.default_subtask_prompt = self._current_subtask = ""
            return result

        def _build_messages(self, memory_main, memory_wrist, recent_main, recent_wrist):
            return pp.build_messages(contract, vars(self.task_info), memory_main, memory_wrist,
                                     recent_main, recent_wrist, use_wrist=self.use_wrist)

        def predict_raw(self, step, frames):
            if type(step) is not int or step < 0 or len(frames) != 5:
                raise ValueError("Expected action clock and five recent camera pairs")
            if any(len(pair) != 2 or pair[0] is None or pair[1] is None for pair in frames):
                raise ValueError("Missing dual-camera context")
            if not _PARSER_LOCK.acquire(blocking=False):
                raise RuntimeError("Concurrent or reentrant planner generation is forbidden")
            try:
                if namespace.get("_parse_output_no_mapping") is not original_parse:
                    raise RuntimeError("Official parser changed outside this synchronous binding")
                raw = []

                def capture(text, max_pos):
                    if not isinstance(text, str):
                        raise TypeError("Expected exact decoded VLM text")
                    raw.append(text)
                    return original_parse(text, max_pos)

                # The original infer_sync resolves its parser in this module's
                # globals. Capture before its 600-character trace truncation.
                namespace["_parse_output_no_mapping"] = capture
                try:
                    super().infer_sync(step, frames)
                finally:
                    namespace["_parse_output_no_mapping"] = original_parse
                    self.default_subtask_prompt = self._current_subtask = ""
                if len(raw) != 1:
                    raise RuntimeError("Expected exactly one raw model generation, not a fallback")
                return raw[0]
            finally:
                _PARSER_LOCK.release()

    return Planner(base_model_dir=str(model), processor_model_dir=str(processor), lora_path="none",
                   instruction="", system_prompt=contract["profiles"][profile["prompt_profile"]]["system"],
                   prompt_profile="task1_kf5", n_recent=5, d_merge=6, k_max=0, use_keyframe_memory=True,
                   max_new_tokens=256, device=device, logger=logger, vlm_model_type="qwen3_vl",
                   enable_thinking=False, crop_right_half=False, use_wrist=True, task_info=task_info)


def _required(observation, names):
    for name in names:
        if name not in observation or observation[name] is None:
            raise ValueError(f"Missing required public observation; no fallback: {name}")


def frame_transform(base, args):
    """Bind the original observation-only VLM transform, never a camera renderer."""
    args = deepcopy(args)
    expected = dict(vlm_input_profile="fullvlm_256", vlm_match_vla_preprocess=False,
                    vlm_use_openpi_camera_pose=False, vlm_match_training_jpeg_roundtrip=False,
                    vlm_use_wrist=True, vlm_match_fullvlm_source_square=True,
                    vlm_source_square_size=256, vlm_resize_for_training=True,
                    vlm_train_width=256, vlm_train_height=256, resize_size=256)
    for name, value in expected.items():
        actual = getattr(args, name, None)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Changed frozen observation-only VLM profile: {name}")

    def transform(public):
        _required(public, _CAMERAS)
        return base._extract_vlm_frame(None, public, args, None)

    return transform


def to_element(base):
    """Bind unchanged VLA preprocessing to the accepted raw prompt, without defaults."""
    def transform(public, prompt):
        _required(public, _CAMERAS + _PROPRIO)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("VLA requires a nonempty accepted raw VLM prompt")
        element = base.obs_to_pi_element(public, resize_size=256, prompt=prompt)
        if element.get("prompt") != prompt:
            raise ValueError("Official VLA element changed the accepted raw prompt")
        return element

    return transform
