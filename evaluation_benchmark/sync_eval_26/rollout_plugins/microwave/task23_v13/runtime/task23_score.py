"""Offline evaluation of Task23's three successive microwave predicates on captured arrays."""
from . import offline_score as capture


def score_task23(model_record, initial_snapshot, frames, official_root, *, horizon=2000):
    if len(frames) != horizon or horizon < 1:
        raise ValueError("Expected the full control horizon")
    official, hashes = capture.load_official(official_root)
    model = capture.capture_model(model_record, initial_snapshot)
    for body in ("cream_cheese_1", "popcorn_1", "microwave_1"):
        capture.require_name(model, "body", body)
    env = lambda snapshot: capture.Env(capture.Sim(model, capture.capture_data(snapshot)))
    state = official._build_initial_state(env(initial_snapshot))
    specs = official._task_specs(23)
    stages = {spec.name: False for spec in specs}
    stage_index = 0
    stage_steps = {}
    start = state["step_idx"]
    cutoff = None
    for index, frame in enumerate(frames, 1):
        if frame["schema"] != capture.FRAME_SCHEMA or frame["model_step"] != index or frame["runner_t"] != index + 10 or type(frame["native_done"]) is not bool:
            raise ValueError("Invalid capture frame or clock")
        if cutoff is not None:
            continue
        official._update_state(capture.observation_projection(frame["obs"]), state)
        current = specs[stage_index]
        if current.check_fn(env(frame["snapshot"]), state, start):
            stages[current.name] = True
            stage_steps[current.name] = index
            stage_index += 1
            start = state["step_idx"]
        if frame["native_done"] or official._stage_success_from_stage_done(23, stages):
            cutoff = index
    return dict(task_id=23, scorer_commit=capture.OFFICIAL_COMMIT, stage_done=stages,
                stage_success=bool(official._stage_success_from_stage_done(23, stages)),
                stage_model_steps=stage_steps, scored_model_steps=cutoff or horizon, scorer_hashes=hashes)
