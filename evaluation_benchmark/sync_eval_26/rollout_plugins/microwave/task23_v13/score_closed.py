from pathlib import Path
import json, sys
from runtime.snapshot_record import load_capture, write_json_new
from runtime.task23_score import score_task23
root, official, manifest = map(Path,sys.argv[1:])
episode=root/'episode'
control=json.loads((episode/'control_complete.json').read_text())
inv=json.loads((episode/'online_invariants.json').read_text())
assert inv['normal_completion'] and not inv['official_scoring_calls'] and not inv['cleanup_errors']
videos=json.loads((episode/'video_complete.json').read_text())
assert videos['frames']==2000 and all(Path(v).stat().st_size>0 for v in videos['files'])
seal=control['capture']['seal_sha256']
model,initial,frames,meta=load_capture(episode/'capture',expected_seal_sha256=seal)
import hashlib
identity=hashlib.sha256(manifest.read_bytes()).hexdigest()
provenance=model['provenance']
assert provenance['policy_manifest']==identity and provenance['task_id']==23 and len(frames)==2000 and meta['horizon']==2000
result=score_task23(model,initial,frames,official,horizon=2000)
write_json_new(root/'receipt.json',dict(result,seed=provenance['seed'],manifest_sha256=identity,capture_sha256=seal,videos=videos))
