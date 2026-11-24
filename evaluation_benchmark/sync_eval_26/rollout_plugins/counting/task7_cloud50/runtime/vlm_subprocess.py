"""One persistent official VLM planner per episode, isolated from the renderer."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time

import numpy as np


def require(value, message):
    if not value:
        raise RuntimeError(message)


def publish(path, value):
    path = Path(path)
    pending = path.with_name(path.name + '.pending')
    with pending.open('x') as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False)
    os.link(pending, path)
    pending.unlink()


def frames_payload(frames):
    array = np.asarray(frames)
    require(array.dtype == np.uint8 and array.shape == (5, 2, 256, 256, 3),
            'Require five unchanged dual-camera uint8 RGB frames')
    stream = BytesIO()
    np.savez(stream, frames=array)
    return stream.getvalue()


def read_request(request, directory, sequence):
    require(isinstance(request, dict) and set(request) == {'sequence', 'step', 'frames_sha256'},
            'Only the action clock and hashed RGB may enter VLM IPC')
    require(type(request['sequence']) is int and request['sequence'] == sequence
            and type(request['step']) is int and request['step'] == sequence * 25
            and sequence in range(100), 'Unexpected VLM request sequence/action clock')
    raw = (Path(directory) / f'frames_{sequence:03}.npz').read_bytes()
    require(sha256(raw).hexdigest() == request['frames_sha256'], 'VLM frame payload hash changed')
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        require(data.files == ['frames'], 'VLM payload contains non-RGB fields')
        frames = data['frames']
    require(frames.shape == (5, 2, 256, 256, 3) and frames.dtype == np.uint8,
            'Malformed VLM RGB payload')
    return [(pair[0], pair[1]) for pair in frames]


def validate_reply(reply, request):
    require(isinstance(reply, dict) and set(reply) == set(request) | {'raw_vlm_output'},
            'Unexpected VLM reply fields')
    require(all(type(reply[k]) is type(v) and reply[k] == v for k, v in request.items())
            and isinstance(reply['raw_vlm_output'], str), 'VLM reply identity/text mismatch')
    return reply['raw_vlm_output']


def validate_audit(directory, *, producer, mapping, expected_steps):
    directory = Path(directory)
    ready = json.loads((directory/'ready.json').read_bytes())
    result = json.loads((directory/'worker_complete.json').read_bytes())
    exited = json.loads((directory/'worker_exit.json').read_bytes())
    require(ready['producer_commit'] == producer and ready['uid'] == os.getuid()
            and ready['job_id'] == mapping['job_id'] and ready['step_id'] == mapping['step_id']
            and ready['gpu_uuid'] == mapping['cuda_uuid']
            and exited == {'pid': ready['pid'], 'returncode': 0}, 'VLM worker source/device/exit mismatch')
    require(result == {'steps': expected_steps, 'official_scoring_calls': [], 'planner_resets': 1},
            'VLM worker calls/sentinel/reset audit failed')
    for sequence, step in enumerate(expected_steps):
        request = json.loads((directory/f'request_{sequence:03}.json').read_bytes())
        require(request['sequence'] == sequence and request['step'] == step, 'VLM audit clock mismatch')
        read_request(request, directory, sequence)
        validate_reply(json.loads((directory/f'reply_{sequence:03}.json').read_bytes()), request)
    return {'status': 'PASS', 'predictions': len(expected_steps), 'worker': ready}


class VlmSubprocess:
    default_subtask_prompt = ''
    _current_subtask = ''

    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path).resolve(strict=True)
        self.manifest = json.loads(self.manifest_path.read_bytes())
        self.directory = Path(self.manifest['run_dir'])/'vlm_worker'
        self.directory.mkdir()
        self.process = self.log = None
        self.steps = []
        self.reset = False

    def reset_episode(self, instruction='', run_dir=None, logger=None):
        expected = Path(self.manifest['run_dir'])/'online'/f"task{self.manifest['task_id']}"/'ep0'
        require(not self.reset and not instruction and Path(run_dir) == expected and logger is None,
                'Only one blank-prompt planner reset in the bound episode is allowed')
        self.reset = True

    def assert_renderer_cpu(self):
        import torch
        require(not torch.cuda.is_initialized(), 'Renderer unexpectedly initialized Torch CUDA')

    def wait(self, name, timeout):
        deadline = time.monotonic() + timeout
        path = self.directory/name
        while time.monotonic() < deadline:
            require(self.process.poll() is None, 'VLM worker exited before its reply')
            if path.is_file():
                return json.loads(path.read_bytes())
            time.sleep(0.02)
        raise TimeoutError('VLM worker did not respond within the bound timeout')

    def start(self):
        require(self.reset and self.process is None, 'Start VLM worker once after env initialization')
        self.assert_renderer_cpu()
        self.log = (self.directory/'worker.log').open('x')
        # Inherit the actor process group; the existing watchdog owns the whole
        # group, never the independently retained holder or VLA service.
        self.process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
            '--manifest', str(self.manifest_path)], stdin=subprocess.PIPE, text=True,
            stdout=self.log, stderr=subprocess.STDOUT)
        ready = self.wait('ready.json', self.manifest['protocol']['infrastructure']['vlm_start_timeout_sec'])
        mapping = json.loads(Path(self.manifest['gpu_mapping']['path']).read_bytes())
        require(ready == {'pid': self.process.pid, 'uid': os.getuid(),
                'job_id': mapping['job_id'], 'step_id': mapping['step_id'],
                'gpu_uuid': mapping['cuda_uuid'], 'producer_commit': self.manifest['producer_commit']},
                'VLM worker ready identity mismatch')
        self.assert_renderer_cpu()

    def predict_raw(self, step, frames):
        self.assert_renderer_cpu()
        sequence = len(self.steps)
        require(self.process is not None and type(step) is int and step == sequence*25
                and sequence in range(100), 'Unexpected VLM IPC action clock')
        raw = frames_payload(frames)
        path = self.directory/f'frames_{sequence:03}.npz'
        with path.open('xb') as stream:
            stream.write(raw)
        request = {'sequence': sequence, 'step': step, 'frames_sha256': sha256(raw).hexdigest()}
        publish(self.directory/f'request_{sequence:03}.json', request)
        self.process.stdin.write(json.dumps(request)+'\n')
        self.process.stdin.flush()
        reply = self.wait(f'reply_{sequence:03}.json',
                          self.manifest['protocol']['infrastructure']['vlm_reply_timeout_sec'])
        output = validate_reply(reply, request)
        self.assert_renderer_cpu()
        self.steps.append(step)
        return output

    def close(self):
        if self.process is None:
            if self.log is not None:
                self.log.close()
            return
        process, self.process = self.process, None
        try:
            close_error = None
            try:
                process.stdin.close()
            except OSError as exc:
                close_error = repr(exc)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            publish(self.directory/'worker_exit.json', {'pid': process.pid, 'returncode': process.returncode})
            require(process.returncode == 0 and close_error is None, 'VLM worker failed during close')
        finally:
            self.log.close()


def worker(manifest_path):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from runtime.evaluate_online import bound_json, load_base_without_cuda_import_conflict, ScoringCallBan
    from runtime.model_inputs import InputReceipt, verify_vlm_inputs
    from runtime.online_bindings import build_planner
    from runtime.source_binding import verify_execution_source
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest['schema'] == 'online-evaluation-run-v2'
            and manifest_path == Path(manifest['run_dir'])/'run_manifest.json'
            and manifest['unix_user'] == pwd.getpwuid(os.getuid()).pw_name
            and manifest['slurm_job_id'] == os.environ['SLURM_JOB_ID'], 'Wrong VLM worker run identity')
    require(verify_execution_source(root, manifest['producer_commit']) == bound_json(manifest['execution_source']),
            'VLM worker not executing the bound source')
    require(manifest['protocol'] == json.loads((root/'configs/online_protocol_v3.json').read_bytes()),
            'Changed VLM worker protocol')
    mapping = bound_json(manifest['gpu_mapping'])
    require(mapping['step_id'] == os.environ['SLURM_STEP_ID']
            and mapping['cuda_uuid'] == os.environ['CUDA_VISIBLE_DEVICES'], 'Wrong VLM worker GPU/step')
    inputs = InputReceipt.from_dict(bound_json(manifest['vlm_inputs']))
    require(inputs['view_path'] == manifest['vlm_checkpoint'], 'Wrong VLM input view')
    directory = Path(manifest['run_dir'])/'vlm_worker'
    base = load_base_without_cuda_import_conflict(manifest['official_root'], mapping)
    task = base.load_task_infos(Path(manifest['task_config']))[manifest['task_id']]
    base._seed_everywhere(manifest['seed'])
    planner = build_planner(base, task_info=task, model_dir=inputs['view_path'],
        processor_dir=inputs['view_path'], device='cuda:0')
    try:
        import torch
        require(torch.cuda.is_initialized() and torch.cuda.device_count() == 1
                and all(p.device.type == 'cuda' and p.device.index == 0 for p in planner.model.parameters()),
                'VLM parameters are not on the one allocated CUDA device')
        verify_vlm_inputs(inputs)
        planner.reset_episode(instruction='', run_dir=Path(manifest['run_dir'])/'online'/f'task{task.task_id}'/'ep0', logger=None)
        require(not planner.default_subtask_prompt and not planner._current_subtask, 'Default prompt in VLM worker')
        from runtime.provenance import snapshot_imports
        snapshot_imports('vlm_worker')
        blocked = {base.stage_eval.__file__, base.ec.__file__,
                   str(Path(base.stage_eval.__file__).with_name('shared_pour_counter.py'))}
        steps = []
        with ScoringCallBan(blocked) as ban:
            publish(directory/'ready.json', {'pid': os.getpid(), 'uid': os.getuid(),
                'job_id': mapping['job_id'], 'step_id': mapping['step_id'],
                'gpu_uuid': mapping['cuda_uuid'], 'producer_commit': manifest['producer_commit']})
            for line in sys.stdin:
                request = json.loads(line)
                frames = read_request(request, directory, len(steps))
                raw = planner.predict_raw(request['step'], frames)
                require(isinstance(raw, str), 'VLM must return the exact decoded string')
                ban.assert_clean()
                publish(directory/f'reply_{len(steps):03}.json', dict(request, raw_vlm_output=raw))
                steps.append(request['step'])
            ban.assert_clean()
        verify_vlm_inputs(inputs)
        publish(directory/'worker_complete.json', {'steps': steps, 'official_scoring_calls': ban.violations,
                                                  'planner_resets': 1})
    finally:
        planner.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    worker(parser.parse_args().manifest)
