"""The Task 7 prompt template and camera block ordering used by the actor."""
import hashlib
import json
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/prompt_profiles.json"
ENGLISH = "english_reference_no_candidate"
CAMERAS = ("agentview_rgb", "eye_in_hand_rgb")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_contract(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    raw = path.read_bytes()
    contract = json.loads(raw)
    require(contract["schema"] == "prompt-contract-v1", "Unknown prompt contract schema")
    require(set(contract["profiles"]) == {ENGLISH}, "Missing/unknown Task 7 prompt profile")
    for profile in contract["profiles"].values():
        require(all(isinstance(profile.get(key), str) and profile[key]
                    for key in ("system", "prefix", "history", "recent", "footer")),
                "Incomplete prompt profile template")
    require(set(contract["task_profiles"]) == {"7"}, "Expected only the Task 7 prompt profile")
    contract["identity"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                            "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for task in contract["task_profiles"]:
        profile_record(contract, int(task))
    return contract


def profile_record(contract, task):
    require(type(task) is int, "Prompt task_id must be an integer")
    name = contract["task_profiles"].get(str(task))
    require(name == ENGLISH and name in contract["profiles"],
            f"Missing/unknown explicit prompt profile for task{task}: {name!r}")
    return {"prompt_profile": name, "prompt_contract_sha256": contract["identity"]["sha256"],
            "prompt_helper_sha256": contract["identity"]["helper_sha256"]}


def build_messages(contract, task, memory_main, memory_wrist, recent_main, recent_wrist, *, use_wrist=True):
    """Use the official text/image block layout; frame objects stay opaque."""
    identity = profile_record(contract, task["task_id"])
    profile = contract["profiles"][identity["prompt_profile"]]
    require(1 <= len(recent_main) <= 5, "Prompt recent context must contain 1..5 frames")
    wrist = use_wrist and any(x is not None for x in list(memory_wrist) + list(recent_wrist))
    if wrist:
        require(len(memory_main) == len(memory_wrist) and len(recent_main) == len(recent_wrist) and
                all(x is not None for x in list(memory_wrist) + list(recent_wrist)),
                "Incomplete wrist pairs in prompt context")
    camera_text = (
        "Camera order for every timestep: agentview_rgb, eye_in_hand_rgb. "
        "agentview_rgb is the external main-view camera, and eye_in_hand_rgb is the wrist/end-effector camera."
        if wrist else "Camera: agentview_rgb. agentview_rgb is the external main-view camera."
    )
    block = task["task_block"]
    scene = task.get("scene_description") or task["brief_description"]
    require(isinstance(block, str) and isinstance(scene, str) and
            block == block.strip() and scene == scene.strip(), "Noncanonical task prompt text")
    prefix = profile["prefix"].format(task_block=block, scene_text=scene, camera_text=camera_text)
    content = [{"type": "text", "text": prefix}]
    for main, hand, header in ((memory_main, memory_wrist, "history"), (recent_main, recent_wrist, "recent")):
        if not main:
            continue
        count = len(main) * (2 if wrist else 1)
        content.append({"type": "text", "text": profile[header].format(
            history_frames=len(main), history_images=count, context_frames=len(main), context_images=count)})
        for index, frame in enumerate(main):
            require(frame is not None, "Missing main-camera frame")
            content.append({"type": "image", "image": frame})
            if wrist:
                content.append({"type": "image", "image": hand[index]})
    content.append({"type": "text", "text": profile["footer"]})
    return [{"role": "system", "content": [{"type": "text", "text": profile["system"]}]},
            {"role": "user", "content": content}]


def build_prompt(contract, task, history, recent, cameras=CAMERAS):
    require(type(history) is int and history >= 0 and type(recent) is int,
            "Invalid prompt frame counts")
    require(tuple(cameras) in (CAMERAS, CAMERAS[:1]), "Unknown prompt camera order")
    messages = build_messages(contract, task, [True] * history, [True] * history,
                              [True] * recent, [True] * recent, use_wrist=len(cameras) == 2)
    user = ""
    for part in messages[1]["content"]:
        user += (("\n" if user else "") + part["text"] if part["type"] == "text" else " <image>")
    return messages[0]["content"][0]["text"], user
