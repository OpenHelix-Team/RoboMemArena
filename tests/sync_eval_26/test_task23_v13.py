import csv
import hashlib
from pathlib import Path

from evaluation_benchmark.sync_eval_26.scoring_bridge import (
    OfficialScoringBridge, TASK23_V13_COMMIT, TASK23_V13_PATH,
)
from .conftest import make_external_assets


def test_published_v13_receipts_recompute(tmp_path):
    root = Path(__file__).resolve().parents[2]
    package = root / TASK23_V13_PATH
    bridge = OfficialScoringBridge(root, assets=make_external_assets(tmp_path),
                                  scorer_commit=TASK23_V13_COMMIT)
    assert hashlib.sha256((package / "experiment.sha256").read_bytes()).hexdigest() == (
        "41cfdca418070243c773cbd66afb7d5f6782b96fd451125b2217ecc5c05daa51"
    )
    stages = bridge.stage_names(23)
    assert stages == ["01_Open_Microwave", "02_Place_Cream_Microwave", "03_Place_Popcorn_Microwave"]
    with (package / "results.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [int(r["seed"]) for r in rows] == list(range(50, 100))
    assert sum(int(r["baseline_success"]) for r in rows) == 15
    for row in rows:
        done = {s: bool(int(row[k])) for s, k in zip(stages, ["open_microwave", "place_cream", "place_popcorn"])}
        assert bridge.stage_success(23, done) and int(row["success"]) == 1
        assert bridge.stage_score_pct(23, done) == 100
