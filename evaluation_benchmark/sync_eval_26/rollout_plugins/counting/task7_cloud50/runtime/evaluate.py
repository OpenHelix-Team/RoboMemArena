"""Load the official evaluation modules used by the Task 7 observation actor."""

import importlib.util
import os
from pathlib import Path
import sys

def load_official(root=None):
    root = Path(root or os.environ.get(
        "OFFICIAL_ROOT", Path(__file__).resolve().parents[1] / "source/official"
    )).resolve()
    bench = root / "evaluation_benchmark"
    entry = bench / "async_vlm26_reference/eval_fullvlm26_async_vlm_vla.py"
    if not entry.is_file() or not (root / "bddl").is_dir():
        raise FileNotFoundError(f"Expected official repository with evaluation_benchmark and bddl: {root}")
    # Both trees contain eval_common.py. Choose the official scripts API, never
    # the similarly named old retry/runtime API, before any evaluator import.
    paths = [bench / "scripts", bench / "openpi_minimal_runtime", bench / "libero_fork"]
    for name in ("eval_common", "policy_adapter", "task2_26_reference_stage", "shared_pour_counter",
                 "eval_task1_qwen3_async_openpi_inference_vla_cam", "keyframe_selection", "robocerebra_adapter"):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(bench):
            raise RuntimeError(f"Contaminated module {name}: {module.__file__}")
    path_strings = [str(path) for path in paths]
    sys.path[:] = path_strings + [path for path in sys.path if path not in path_strings]
    spec = importlib.util.spec_from_file_location("_closedloop_official", entry)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if Path(module.ec.__file__).resolve() != (bench / "scripts/eval_common.py").resolve():
        raise RuntimeError(f"Wrong eval_common API: {module.ec.__file__}")
    return module


if __name__ == "__main__":
    raise SystemExit("Legacy stage-assisted evaluation is disabled")
