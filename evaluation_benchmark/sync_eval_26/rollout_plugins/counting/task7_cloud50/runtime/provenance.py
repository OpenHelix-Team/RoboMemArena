"""Archive imported local baseline code without editing the shared baseline."""
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import sys


def snapshot_imports(label):
    out = Path(os.environ["OUT_ROOT"]) / "dependency_source" / label
    out.mkdir(parents=True, exist_ok=False)
    roots = [Path(os.environ[name]).resolve() for name in ("OPENPI_ROOT", "OPENPI_INFERENCE_ROOT")]
    manifest = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        path = Path(file).resolve()
        if path.suffix != ".py" or not path.is_file():
            continue
        for index, root in enumerate(roots):
            if path.is_relative_to(root) and "site-packages" not in path.parts:
                key = f"root{index}/" + str(path.relative_to(root))
                if key not in manifest:
                    target = out / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    manifest[key] = {"source": str(path), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
                break
    versions = {}
    for name in ("torch", "jax", "jaxlib", "transformers", "mujoco", "robosuite", "numpy", "opencv-python", "orbax-checkpoint"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    with (out / "manifest.json").open("x") as stream:
        json.dump({"python": sys.version, "roots": [str(root) for root in roots],
                   "files": manifest, "versions": versions}, stream, indent=2)
