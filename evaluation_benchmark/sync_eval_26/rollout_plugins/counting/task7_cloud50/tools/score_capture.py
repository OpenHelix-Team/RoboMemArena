#!/usr/bin/env python3
"""Score a closed capture in a separate process, never during actor control."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.offline_score import score_episode
from runtime.snapshot_record import file_sha, load_capture, write_json_new
from runtime.runner_parity import ParityMismatch, compare_capture


def score_closed_capture(capture, seal_sha256, task, out, *, official_root, expected_horizon=2500):
    capture, out = Path(capture).resolve(strict=True), Path(out).resolve()
    if out.is_relative_to(capture):
        raise ValueError("Scoring output must be outside the sealed capture")
    model, initial, frames, seal = load_capture(capture, expected_seal_sha256=seal_sha256)
    if (seal["horizon"] != expected_horizon or model["horizon"] != expected_horizon
            or model["provenance"].get("task_id") != task):
        raise ValueError("Capture task or predetermined control budget mismatch")
    result = score_episode(task, model, initial, frames, max_steps=expected_horizon,
                           official_root=official_root)
    result["capture_identity"] = {"path": str(Path(capture).resolve()), "seal_sha256": seal_sha256,
                                  "provenance": model["provenance"]}
    result["scoring_entry"] = {"path": str(Path(__file__).resolve()), "sha256": file_sha(__file__)}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json_new(out / "official_score.json", result)
    # Preserve the official reference's historical goal column mapping: this
    # rate is stage percentage / 100, not the binary goal_success returned above.
    row = {"task_id": task, "status": "completed", "error": "",
           "stage_score_pct": result["stage_score_pct"],
           "stage_success_rate": float(result["stage_success"]),
           "goal_success_rate": result["stage_score_pct"] / 100,
           "extra_pour_detected": result["extra_pour_detected"],
           "failure_reason": result["failure_reason"],
           "control_frames": expected_horizon, "scored_frames": result["scored_frames"]}
    write_json_new(out / "summary.json", [row])
    with (out / "summary.tsv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    write_json_new(out / "metric_mapping.json", {
        "stage_success_rate": "binary required stages complete, monitor complete, no extra pour",
        "stage_score_pct": "unchanged official stage percentage",
        "goal_success_rate": "historical reference summary stage_score_pct / 100; not BDDL goal",
        "official_score.goal_success": "original reference episode return, binary stage_success alias",
        "not_a_benchmark_submission": True})
    try:
        parity = compare_capture(task, model, initial, frames, official_root)
    except ParityMismatch as exc:
        write_json_new(out / "runner_parity.json", dict(exc.receipt, capture_identity=result["capture_identity"]))
        raise
    write_json_new(out / "runner_parity.json", dict(parity, capture_identity=result["capture_identity"]))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--seal-sha256", required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--official-root", type=Path, default=ROOT / "source/official")
    args = parser.parse_args()
    result = score_closed_capture(args.capture, args.seal_sha256, args.task, args.out,
                                  official_root=args.official_root)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
