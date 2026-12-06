"""Run one frozen Task23 v13 episode from the synchronous dispatcher."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bind_assets(package, model, norm, model_view):
    expected = json.loads((package / "weights.json").read_text())
    for name, digest in expected.items():
        source = model / name
        if sha256(source) != digest:
            raise ValueError(f"Wrong frozen Task23 asset: {name}")
        destination = (package if name.startswith("controller/") else model_view) / source.name
        if destination.is_symlink() and destination.resolve() == source.resolve():
            continue
        destination.symlink_to(source.resolve())
    if sha256(norm) != "4f71f864b3d34e3b58616d5c01b5efa86e57b317e014a091f62f9ef13ba67a8a":
        raise ValueError("Wrong VLA 35999 normalization")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def launch():
    env = os.environ.copy()
    output = Path(env["OUTPUT_DIR"]).resolve()
    package = Path(env["SOURCE_CWD"]).resolve()
    if not package.is_relative_to(output / "runtime_source"):
        raise ValueError("Expected a per-episode source overlay")
    model = Path(env["VLM_CHECKPOINT"])
    norm = Path(env["NORM_STATS_PATH"])
    runtime = Path(env["OFFICIAL_RUNTIME_ROOT"])
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(devices) != 3 or len(set(devices)) != 3:
        raise ValueError("Task23 v13 needs an isolated three-GPU allocation")
    # The accepted worker assigned the first two visible UUIDs to VLA/VLM.
    # Its separate EGL renderer selects ordinal 2 in this allocation.
    env.pop("MUJOCO_EGL_DEVICE_ID", None)
    work = output / "v13"
    work.mkdir()  # Do not overwrite a previous capture.
    model_view = work / "vlm"
    model_view.mkdir()
    bind_assets(package, model, norm, model_view)
    env.update(
        OUT_ROOT=str(work),
        PORT=env.get("PORT") or str(free_port()),
        VLA_POLICY=env["VLA_CHECKPOINT"],
        VLA_NORM_DIR=str(norm.parent),
        VLM_CKPT=str(model_view),
        VLA_CUDA_VISIBLE_DEVICES=devices[0],
        VLM_CUDA_VISIBLE_DEVICES=devices[1],
        ROBOMEMARENA_ROOT_BDDL_DIR=str(runtime / "bddl"),
        ROBOMEMARENA_OFFICIAL_BDDL_DIR=str(runtime / "evaluation_benchmark/bddl"),
        EVAL_PY=str(package / "run_isolated3.py"),
        TASKS_JSON="[23]", NUM_TRIALS="1",
        AUTONOMOUS_MANIFEST=sha256(package / "experiment.sha256"),
        ENDPOSE_HOLD_TARGETS_JSON="unused",
        ENDPOSE_TARGET_PASSAGE_COUNTS_JSON="unused",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(["bash", str(package / "pilot-launch.sh")], env=env, check=True)
    render = json.loads((work / "render_invariants.json").read_text())
    if render["steps"] != 2010 or render["scoring_calls"]:
        raise ValueError("Invalid renderer invariants")
    python = env.get("INFER_PYTHON") or str(Path(env["INFER_ROOT"]) / ".venv/bin/python")
    subprocess.run([python, "-B", str(package / "score_closed.py"), str(work),
                    str(package / "official"), str(package / "experiment.sha256")],
                   env=env, check=True)
    path = work / "receipt.json"
    receipt = json.loads(path.read_text())
    if receipt["seed"] != int(env["SEED"]) or receipt["manifest_sha256"] != env["AUTONOMOUS_MANIFEST"]:
        raise ValueError("Scored episode identity does not match this request")
    result = dict(receipt, episode_index=int(env["EPISODE_INDEX"]), source_seed=receipt["seed"],
                  source_episode=0, score_log=str(path), video_paths=receipt["videos"]["files"],
                  prompt_trace=str(work / "episode/task23/ep0/accepted_prompts.jsonl"),
                  termination_reason="fixed_horizon")
    with Path(env["OFFICIAL_RESULT_JSON"]).open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    launch()
