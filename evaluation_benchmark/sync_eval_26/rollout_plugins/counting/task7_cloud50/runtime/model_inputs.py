"""Exact locked-file VLM input views, with no model or checkpoint imports.

validate_vlm_inputs(asset_path, lock, verify_hashes=True,
                    allowed_source_roots=approved_roots) -> InputReceipt
receipt.materialize_view(new_directory) -> InputReceipt with view_path
verify_vlm_inputs(receipt) -> None

Preparation streams every locked file (including weights); run that gate in the
approved runtime, not as a login-node metadata probe. Verification is stat/path/
inventory based, NOT another full-byte hash. Call it immediately before and after
construction. Symlink views cannot make shared targets immutable or prove which
bytes a concurrent reader consumed. Use local_files_only=True and no remote code.
Both model_dir and processor_dir must be receipt["view_path"], never source_path.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat


SCHEMA = "locked-vlm-input-view-v1"
CORE_FILES = frozenset({"chat_template.jinja", "config.json", "generation_config.json",
                        "model.safetensors", "processor_config.json", "tokenizer.json", "tokenizer_config.json"})
OPTIONAL_FILES = frozenset({"lfp_config.json", "predimem_s2_config.json", "trainer_state.json"})
# Observed native checkpoint/export metadata. No wildcard .py/.pt/.bin permission:
# all these entries are excluded from the view, including zero_to_fp32.py.
# HF processing_utils/image_processing_base/video_processing_utils select named
# processor/template configs; no training-state directory is a required input.
TRAINING_FILES = frozenset({"latest", "scheduler.pt", "training_args.bin", "zero_to_fp32.py",
                            "lfp_head.pt", "predictive_coding_head.pt", "assets_manifest.tsv", "hydrate.log"})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class InputReceipt:
    """Immutable canonical payload; mutable exports never alias gate state."""
    _payload: str

    @classmethod
    def from_dict(cls, value):
        value = deepcopy(value)
        identity = value.pop("identity_sha256", None)
        result = _receipt(value)
        require(result.to_dict()["identity_sha256"] == identity, "Input receipt identity mismatch")
        verify_vlm_inputs(result)
        return result

    def to_dict(self):
        value = json.loads(self._payload)
        value["identity_sha256"] = hashlib.sha256(self._payload.encode()).hexdigest()
        return value

    def __getitem__(self, name):
        return self.to_dict()[name]

    def materialize_view(self, destination):
        return _materialize_view(self, destination)


def _receipt(value):
    return InputReceipt(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _state(value):
    return {name: getattr(value, "st_" + name) for name in
            ("dev", "ino", "mode", "size", "mtime_ns", "ctime_ns")}


def _inventory(root):
    result = {}
    for path in sorted(root.iterdir()):
        native = path.lstat()
        require(stat.S_ISREG(native.st_mode) or stat.S_ISDIR(native.st_mode) or stat.S_ISLNK(native.st_mode),
                "Unsupported source entry: " + path.name)
        result[path.name] = {"lstat": _state(native),
                             "link": os.readlink(path) if path.is_symlink() else None}
    return result


def _training_only(name, path):
    # These are root names only. Never recurse into/read/unpickle train metadata.
    if re.fullmatch(r"(?:global_step[0-9]+|checkpoint-[0-9]+)", name):
        return path.is_dir()
    return (name in TRAINING_FILES or re.fullmatch(r"rng_state(?:_[0-9]+)?\.pth", name)) and not path.is_dir()


def _resolved_file(path, allowed):
    target = path.resolve(strict=True)
    require(any(target.is_relative_to(root) for root in allowed), "Source symlink escape: " + str(path))
    require(target.is_file(), "Locked input is not a regular file: " + str(path))
    return target


def _hash_file(path, target):
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode), "Nonregular locked input")
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    require(_state(before) == _state(after) == _state(target.stat())
            and path.resolve(strict=True) == target, "Input changed while hashing: " + str(path))
    return digest.hexdigest(), _state(after)


def validate_vlm_inputs(model_root, lock, verify_hashes=True, *, allowed_source_roots=()):
    """Bind the asset path, lock, actual source files and complete root inventory.

    The caller binds the lock bytes/source commit and approved external roots in
    its manifest. External checkpoint-export symlinks are allowed ONLY beneath
    explicit approved roots; they are never inferred from the symlinks themselves.
    False is metadata-only: no file contents are read and materialization is
    forbidden. True hashes all locked bytes and is required on the GPU worker.
    Persist receipt.to_dict() outside source/view, binding identity_sha256 in the
    enclosing run manifest. This module never writes into shared checkpoints.
    """
    require(type(verify_hashes) is bool, "verify_hashes must be a boolean")
    lock = deepcopy(lock)
    require(isinstance(lock, dict) and isinstance(lock.get("path"), str), "Missing frozen lock path")
    source = Path(lock["path"])
    require(source.is_absolute() and source == Path(model_root), "Asset/lock source path mismatch")
    require(source.is_dir(), "Missing VLM source root")
    root = source.resolve(strict=True)
    files = lock.get("files")
    require(isinstance(files, dict) and CORE_FILES <= files.keys()
            and files.keys() <= CORE_FILES | OPTIONAL_FILES, "Incomplete/unsupported frozen VLM file set")
    require(all(isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d) for d in files.values()),
            "Invalid frozen file SHA256")
    allowed = {root}
    for candidate in allowed_source_roots:
        path = Path(candidate)
        require(path.is_absolute() and path.is_dir(), "Require explicit existing absolute source roots")
        path = path.resolve(strict=True)
        require(path != Path(path.anchor), "Filesystem-wide source permission is forbidden")
        allowed.add(path)
    inventory = _inventory(source)
    ignored = []
    for name in inventory:
        if name not in files:
            require(_training_only(name, source / name), "Unlocked inference/unknown source entry: " + name)
            ignored.append(name)
    require(files.keys() <= inventory.keys(), "Missing locked VLM inputs")
    verified = {}
    for name, expected in sorted(files.items()):
        path = source / name
        target = _resolved_file(path, allowed)
        digest, state = _hash_file(path, target) if verify_hashes else (None, _state(target.stat()))
        require(not verify_hashes or digest == expected, "Frozen VLM input hash mismatch: " + name)
        verified[name] = {"source_path": str(path), "resolved_path": str(target),
                          "sha256": digest, "expected_sha256": expected, "stat": state}
    require(source.resolve(strict=True) == root and _inventory(source) == inventory,
            "Source inventory changed during preparation")
    receipt = {"schema": SCHEMA, "source_path": str(source), "source_resolved_path": str(root),
               "view_path": None, "allowed_source_roots": sorted(str(path) for path in allowed),
               "lock_content_sha256": _digest({"path": str(source), "files": files}),
               "files": verified, "source_inventory": inventory, "ignored_training_entries": ignored,
               "hashes_verified": verify_hashes,
               "status": "LOCKED_BYTES_VALIDATED" if verify_hashes else "METADATA_ONLY_NOT_INFERENCE_VALIDATED",
               "verification_scope": "Root entries only, training contents excluded; full locked SHA only when hashes_verified; later checks stat/path/inventory; targets remain shared"}
    _check_drift(receipt)
    return _receipt(receipt)


def _materialize_view(receipt, destination):
    verify_vlm_inputs(receipt)
    record = receipt.to_dict()
    record.pop("identity_sha256")
    allowed = [Path(path) for path in record["allowed_source_roots"]]
    view = Path(destination).absolute()
    require(not view.exists() and not view.is_symlink(), "Input view must be new")
    view = view.resolve(strict=False)
    require(not any(view.is_relative_to(path) for path in allowed), "View must not modify a source checkpoint tree")
    view.mkdir(parents=True, exist_ok=False)
    for name, item in record["files"].items():
        # Constructor cannot follow a later alias retarget into another source.
        (view / name).symlink_to(item["resolved_path"])
    record["view_path"] = str(view)
    result = _receipt(record)
    verify_vlm_inputs(result)
    return result


def verify_vlm_inputs(receipt):
    """Fail on ordinary source/view drift; no model imports or large rereads.

    This is not proof against a privileged writer spoofing metadata or a change
    during model construction. Revalidate after construction before inference;
    any discrepancy invalidates the run rather than blessing loaded tensors.
    """
    require(isinstance(receipt, InputReceipt), "Expected immutable InputReceipt")
    record = receipt.to_dict()
    require(record.get("schema") == SCHEMA and record.get("hashes_verified") is True,
            "Metadata-only receipt cannot authorize inference")
    _check_drift(record)


def _check_drift(receipt):
    source = Path(receipt["source_path"])
    require(source.resolve(strict=True) == Path(receipt["source_resolved_path"])
            and _inventory(source) == receipt["source_inventory"], "Source path/inventory drift")
    view = Path(receipt["view_path"]) if receipt["view_path"] is not None else None
    if view is not None:
        require(view.is_dir() and not view.is_symlink() and view.resolve(strict=True) == view
                and {p.name for p in view.iterdir()} == set(receipt["files"]), "Input view inventory drift")
    allowed = [Path(path) for path in receipt["allowed_source_roots"]]
    for name, item in receipt["files"].items():
        target = _resolved_file(source / name, allowed)
        require(str(target) == item["resolved_path"] and _state(target.stat()) == item["stat"],
                "Locked source file drift: " + name)
        if view is not None:
            link = view / name
            require(link.is_symlink() and os.readlink(link) == str(target)
                    and link.resolve(strict=True) == target, "Input view link drift: " + name)
