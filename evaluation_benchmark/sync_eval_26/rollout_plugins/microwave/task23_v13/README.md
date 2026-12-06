# Task 23 · visual context v13

This is the frozen policy that completed Task 23 on all 50 seeds from 50 through 99. The original synchronous policy completed 15 of the same 50 episodes. The three official stages were opening the microwave, placing the cream and placing the popcorn. The [paired results](results.tsv) include the original outcome, each v13 stage and each sealed capture digest.

The robot ran 2,000 actions per episode, with a fresh VLM decision every five actions. Valid forward commands and skips take effect immediately. The controller visually registers the scene to frozen demonstrations, blends their arm motion with OpenPI 35999 and uses robot feedback to track the reference. The VLM receives an RGB estimate of the door state and heuristic progress messages. In this version the message labelled `Completed-subtasks` contains inferences from the wrist and gripper. These are controller observations, not official completion flags. The simulator and scorer record the trajectory for independent scoring after the episode. Evaluation seeds were inspected during development; the five pilot receipts for seeds 55–59 are included in the 50.

## Reproduction

The experiment identity is `41cfdca418070243c773cbd66afb7d5f6782b96fd451125b2217ecc5c05daa51`, the SHA-256 of [experiment.sha256](experiment.sha256). The actor, feedback logic, renderer and scorer are the archived v13 sources. The release adapter stages checked inference files and translates the sealed receipt into the synchronous dispatcher's episode format.

Use the synchronous release's external asset YAML, the clean `d9f83ac` simulation runtime and the OpenPI/inference environments. Set `vlm_checkpoints[23]` to the downloaded `vlm/task23` directory containing the nine v13 inference files and the `controller/` subdirectory. The three controller assets are `demo_policy.npz`, `door_model.npz` and `door_rgb.npz`. [weights.json](weights.json) lists their checksums and those of the VLM. Use `vla_35999` from `huashuolei/PrediMem-SyncEval26` revision `a6c7977cde369ba252d38dfbf78f4ea1d607c920`, including its original normalization. The packaged scorer authenticates the exact upstream sources from commit `830a31ae7c08fb99f514843275cd264a2bf36f16` before scoring the sealed trajectory.

The accepted run used a dedicated allocation with three visible GPUs in order: VLA, VLM and EGL renderer. Use the dispatcher with episode indices 0–49 for seeds 50–99. Each invocation needs a fresh output directory for its episode.

To use an existing verified v13 weight directory, set `SYNC_EVAL_ASSET_CONFIG` and run from the repository root:

```bash
python -m evaluation_benchmark.sync_eval_26.eval_sync_vlm_vla_1_26 \
  --repo-root "$PWD" \
  --profile evaluation_benchmark/sync_eval_26/profiles/v13_task23.yaml \
  --episode-start 0 --num-episodes 50 --output-root "$OUTPUT_ROOT"
```

The VLM and controller files must match the published checksums. The reference launcher uses the OpenPI Python environment under `OPENPI_ROOT` and the inference environment under `INFER_ROOT`. Set `OPENPI_PYTHON` and `INFER_PYTHON` if their interpreters are installed elsewhere.
