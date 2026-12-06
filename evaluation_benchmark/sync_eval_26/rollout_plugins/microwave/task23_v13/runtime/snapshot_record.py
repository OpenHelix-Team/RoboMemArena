"""One-way lossless capture for offline scoring; no physics or predicates."""
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from .offline_score import (FRAME_SCHEMA, MODEL_SCHEMA, SNAPSHOT_SCHEMA,
                            capture_data, capture_model, observation_projection)


CAPTURE_SCHEMA = "counting-sealed-capture-v1"
ARRAY_NAMES = ("body_xpos", "body_xmat", "site_xpos", "site_xmat", "qpos")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def model_record(model):
    result = {"schema": MODEL_SCHEMA, "jnt_qposadr": np.array(model.jnt_qposadr, copy=True)}
    # Preserve native tables AND IDs: robosuite can collapse unnamed entries.
    for kind in ("body", "site", "joint"):
        names = list(getattr(model, kind + "_names"))
        result[kind + "_names"] = names
        lookup = getattr(model, kind + "_name2id")
        result[kind + "_name_to_id"] = {name: int(lookup(name)) for name in names if name is not None}
    return result


def snapshot_record(data):
    return {"schema": SNAPSHOT_SCHEMA, **{name: np.array(getattr(data, name), copy=True)
                                          for name in ARRAY_NAMES}}


class SnapshotRecorder:
    """Capture capabilities belong to the driver, never to OnlineActor."""
    def __init__(self, root, *, read_model, read_snapshot, horizon=2500, warmup=10, provenance):
        if (type(horizon) is not int or horizon < 1 or type(warmup) is not int
                or warmup != 10 or not provenance):
            raise ValueError("Expected fixed horizon, ten warmups and source provenance")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "samples").mkdir()
        self.read_model = read_model
        self.read_snapshot = read_snapshot
        self.model = deepcopy(read_model())
        initial_data = read_snapshot()
        capture_model(self.model, initial_data)
        capture_data(initial_data)
        self.shapes = tuple(initial_data[name].shape for name in ARRAY_NAMES)
        self.horizon, self.warmup = horizon, warmup
        self.warmup_count = self.action_count = self.row_count = 0
        self.initial_written = False
        self.closed = False
        metadata = {key: value for key, value in self.model.items() if key != "jnt_qposadr"}
        metadata.update(provenance=provenance, horizon=horizon, warmup=warmup)
        write_json_new(self.root / "model.json", metadata)
        with (self.root / "model_arrays.npz").open("xb") as stream:
            np.savez(stream, jnt_qposadr=self.model["jnt_qposadr"])

    def _validate_model(self):
        current = self.read_model()
        if (current.keys() != self.model.keys()
                or not np.array_equal(current["jnt_qposadr"], self.model["jnt_qposadr"])
                or current["jnt_qposadr"].dtype != self.model["jnt_qposadr"].dtype
                or any(current[k] != self.model[k] for k in current if k != "jnt_qposadr")):
            raise ValueError("Captured name/address schema changed during episode")

    def __call__(self, *, phase, model_step, runner_t, observation, action, native_done):
        if self.closed:
            raise ValueError("Cannot append after capture closure")
        if type(runner_t) is not int or (model_step is not None and type(model_step) is not int):
            raise ValueError("Capture clock must use native integer indices")
        self._validate_model()
        if phase == "warmup":
            valid = (not self.initial_written and self.warmup_count < self.warmup
                     and model_step is None and runner_t == self.warmup_count + 1)
        elif phase == "initial":
            valid = (not self.initial_written and self.warmup_count == self.warmup
                     and model_step == 0 and runner_t == self.warmup and action is None and native_done is None)
        elif phase == "action":
            valid = (self.initial_written and self.action_count < self.horizon
                     and type(model_step) is int and model_step == self.action_count + 1
                     and runner_t == self.warmup + model_step)
        else:
            valid = False
        if not valid:
            raise ValueError("Noncontiguous capture phase/action clock")
        if phase != "initial":
            if not isinstance(native_done, (bool, np.bool_)):
                raise ValueError("Missing native done recording")
            action = np.asarray(action)
            if action.shape != (7,) or action.dtype.kind not in "fiu" or not np.isfinite(action).all():
                raise ValueError("Invalid captured action")
        snapshot = self.read_snapshot()
        capture_data(snapshot, self.shapes)
        projected = observation_projection(observation)
        arrays = {name: snapshot[name] for name in ARRAY_NAMES}
        observation_kind = "not_dict" if projected is None else "dict"
        quat_kind = "missing"
        if projected is not None and "robot0_eef_quat" in projected:
            quat = projected["robot0_eef_quat"]
            quat_kind = "none" if quat is None else "array"
            if quat is not None:
                arrays["robot0_eef_quat"] = quat
        if action is not None:
            arrays["action"] = action
        relative = f"samples/{self.row_count:05d}.npz"
        with (self.root / relative).open("xb") as stream:
            np.savez(stream, **arrays)
        row = {"schema": FRAME_SCHEMA, "phase": phase, "model_step": model_step,
               "runner_t": runner_t, "native_done": None if native_done is None else bool(native_done),
               "observation_kind": observation_kind, "quat_kind": quat_kind,
               "sample": relative, "sha256": file_sha(self.root / relative)}
        with (self.root / "rows.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.row_count += 1
        if phase == "warmup":
            self.warmup_count += 1
        elif phase == "initial":
            self.initial_written = True
        else:
            self.action_count += 1

    def seal(self, control_result):
        if (self.closed or not self.initial_written or self.warmup_count != self.warmup
                or self.action_count != self.horizon or control_result.get("control_complete") is not True
                or control_result.get("model_actions") != self.horizon
                or control_result.get("warmup_actions") != self.warmup):
            raise ValueError("Cannot seal an incomplete or already closed control capture")
        self._validate_model()
        self.closed = True
        files = {str(path.relative_to(self.root)): file_sha(path)
                 for path in sorted(self.root.rglob("*")) if path.is_file()}
        seal = {"schema": CAPTURE_SCHEMA, "rows": self.row_count, "horizon": self.horizon,
                "warmup": self.warmup, "control_result": control_result, "files": files}
        write_json_new(self.root / "seal.json", seal)
        return {"path": str(self.root.resolve()), "seal_sha256": file_sha(self.root / "seal.json")}


def load_capture(root, *, expected_seal_sha256):
    """Read a sealed capture only; caller must execute scoring in a new process."""
    root = Path(root)
    seal_bytes = (root / "seal.json").read_bytes()
    if hashlib.sha256(seal_bytes).hexdigest() != expected_seal_sha256:
        raise ValueError("Capture seal identity mismatch")
    seal = json.loads(seal_bytes)
    if seal.get("schema") != CAPTURE_SCHEMA or seal.get("warmup") != 10:
        raise ValueError("Invalid capture schema/warmup")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(seal["files"]) | {"seal.json"}:
        raise ValueError("Capture file inventory changed")
    verified = {}
    for relative, digest in seal["files"].items():
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unsafe captured path: " + relative)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Captured file changed: " + relative)
        verified[relative] = raw
    model = json.loads(verified["model.json"])
    with np.load(io.BytesIO(verified["model_arrays.npz"]), allow_pickle=False) as archive:
        model["jnt_qposadr"] = archive["jnt_qposadr"].copy()
    rows = [json.loads(line) for line in verified["rows.jsonl"].splitlines()]
    if len(rows) != seal["rows"] or len(rows) != seal["horizon"] + 11:
        raise ValueError("Missing capture rows")
    initial, frames = None, []
    for index, row in enumerate(rows):
        relative = f"samples/{index:05d}.npz"
        if row["sample"] != relative or row["sha256"] != seal["files"].get(relative):
            raise ValueError("Capture row/file identity mismatch")
        expected_phase = "warmup" if index < 10 else "initial" if index == 10 else "action"
        expected_step = None if index < 10 else index - 10
        expected_t = index + 1 if index < 10 else index
        if (row["schema"] != FRAME_SCHEMA or row["phase"] != expected_phase
                or row["model_step"] != expected_step or row["runner_t"] != expected_t):
            raise ValueError("Capture phase/clock mismatch")
        with np.load(io.BytesIO(verified[relative]), allow_pickle=False) as archive:
            snapshot = {"schema": SNAPSHOT_SCHEMA, **{name: archive[name].copy() for name in ARRAY_NAMES}}
            if row["observation_kind"] == "not_dict":
                obs = None
            elif row["observation_kind"] == "dict":
                kind = row["quat_kind"]
                if kind not in {"missing", "none", "array"}:
                    raise ValueError("Unknown quaternion encoding")
                obs = {} if kind == "missing" else {"robot0_eef_quat": None if kind == "none"
                                                     else archive["robot0_eef_quat"].copy()}
            else:
                raise ValueError("Unknown observation encoding")
        if expected_phase == "initial":
            initial = snapshot
        elif expected_phase == "action":
            frames.append({"schema": FRAME_SCHEMA, "model_step": row["model_step"],
                           "runner_t": row["runner_t"], "native_done": row["native_done"],
                           "snapshot": snapshot, "obs": obs})
    return model, initial, frames, seal
