from copy import deepcopy
_CAMERAS=('agentview_image','robot0_eye_in_hand_image')
_PROPRIO=('robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')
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

