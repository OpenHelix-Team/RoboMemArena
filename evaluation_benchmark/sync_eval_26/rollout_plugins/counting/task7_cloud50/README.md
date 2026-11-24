# Task 7 seed 50–99 evaluation source

This directory contains the observation-only VLM/VLA controller, seeded policy
wrapper, capture recorder, and offline scorer from the November Task 7 run
(`pour_tomato_sauce_frypan`). The original run recorded 18 successes in 50
valid episodes. It used one GPU per episode, a fixed horizon of 2,500 control
steps, a VLM decision every 25 steps, and a five-action VLA prefix. The scoring
process evaluated sealed captures after the controller finished.

| Component | Revision in the run |
| --- | --- |
| Actor | `6d969a63cdcef1c1724e8c58614309c9dde159b3` |
| Job producers | `6d0bb478cbb5cad7d8de680775678778835455e3`, `2c8d6912317842c37485fbc8c2987a57ec2127ba` |
| Official simulation runtime | `830a31ae7c08fb99f514843275cd264a2bf36f16` |
| Official scoring source | `14a89476cf0c03ef7b72b8269a21c67db4295bfa` |
| VLA checkpoint | `35999` at revision `b069015a307caac996a1403c7dc4696aca4367b3` |
| Task 7 VLM | `task7_vlm_cont1000_gtfree_v3` at revision `2bf44962c872353b0f7e7d94f82ed8f77421615f` |

## Rollout source

`runtime/evaluate_online.py` uses the original deployment's manifest schema.
It runs `online_control.py` and starts the synchronous
VLM worker in `vlm_subprocess.py`. `runtime/serve_online.py` contains the
VLA seed reset and service wrapper. The export keeps the actor and scorer
logic and removes site-specific scheduler configuration and training-file
paths. Set `TASK7_ALLOWED_USERS_JSON` to the deployment's JSON list of Unix
accounts when using the actor or service entry point.

The original rollout requires authorized access to the pinned checkpoints, a
compatible inference environment, and a detached read-only source checkout.
The deployment must generate fresh manifests bound to that checkout, its GPU
allocation, and its VLA service. The original cluster launcher and checkpoints
require separate access. The public `profiles/task07.yaml` entry continues to
run the checkpoint and configuration shipped with the synchronous release.

## Score an existing sealed capture

From this directory, with Python 3.10+ and the scoring dependencies installed
(`numpy`, `scipy`, `opencv-python-headless`, `imageio`, and `tqdm`),
pass a checkout of the pinned official scoring source. Its bytes are checked against
[`locks/official_v2.json`](locks/official_v2.json). The scorer runs the
archived reference runner over the same recorded arrays and checks parity.

```bash
python -B tools/score_capture.py \
  --task 7 \
  --capture "$CAPTURE_DIR" \
  --seal-sha256 "$CAPTURE_SEAL_SHA256" \
  --official-root "$OFFICIAL_SCORER_CHECKOUT" \
  --out "$NEW_SCORE_DIR"
```
