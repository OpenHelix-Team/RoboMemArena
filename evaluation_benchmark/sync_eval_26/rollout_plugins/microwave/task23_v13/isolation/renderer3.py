"""Dedicated renderer within the existing Slurm allocation, connected by private socketpair."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.snapshot_record import model_record,snapshot_record
from runtime.online_control import public_observation

class ModelTable(SimpleNamespace):
    def body_name2id(self,key):return self.body_name_to_id[key]
    def joint_name2id(self,key):return self.joint_name_to_id[key]
    def site_name2id(self,key):return self.site_name_to_id[key]

class RenderEnv:
    def __init__(self,**kwargs):
        left,right=socket.socketpair()
        self.pipe=Connection(left.detach())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='2',MUJOCO_EGL_DEVICE_ID='2')
        self.proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),str(right.fileno())],
                                   env=env,pass_fds=(right.fileno(),))
        right.close()
        self.sim=SimpleNamespace()
        self._call('create',kwargs)
    def _call(self,name,value=None):
        self.pipe.send((name,value))
        ok,result=self.pipe.recv()
        if not ok:raise RuntimeError('Simulator worker failed: '+result)
        return result
    def seed(self,seed):return self._call('seed',seed)
    def reset(self):
        public,model,snap=self._call('reset')
        self.sim.model=ModelTable(**model);self.sim.data=SimpleNamespace(**snap)
        return public
    def step(self,action):
        public,reward,done,snap=self._call('step',action)
        self.sim.data=SimpleNamespace(**snap)
        return public,reward,done,{}
    def close(self):
        try:
            if self.proc.poll() is None:self._call('close')
        finally:
            self.pipe.close()
            self.proc.wait(timeout=30)
            if self.proc.returncode:raise RuntimeError(f'Renderer exit {self.proc.returncode}')

def serve(fd):
    from runtime.task23_actor import ScoringCallBan
    pipe=Connection(fd)
    spec=importlib.util.spec_from_file_location('task23_environment_base',os.environ['TASKS2_26_BASE_EVAL_PY'])
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    blocked={base.stage_eval.__file__,base.ec.__file__,str(Path(base.stage_eval.__file__).with_name('shared_pour_counter.py'))}
    ban=ScoringCallBan(blocked)
    count=0;env=None
    try:
        while True:
            name,x=pipe.recv()
            if name=='create':
                base._seed_everywhere(int(os.environ['SEED']))
                env=base.ec._get_env_class()(**x);value=None
            elif name=='seed':
                env.seed(x);value=None
            elif name=='reset':
                obs=env.reset();model=model_record(env.sim.model)
                value=dict(public_observation(obs)),model,snapshot_record(env.sim.data)
            elif name=='step':
                with ban:obs,reward,done,_=env.step(x)
                current=model_record(env.sim.model)
                for k,v in current.items():
                    if k=='jnt_qposadr':assert np.array_equal(v,model[k])
                    else:assert v==model[k]
                value=dict(public_observation(obs)),reward,done,snapshot_record(env.sim.data);count+=1
            elif name=='close':
                env.close();env=None
                path=Path(os.environ['OUT_ROOT'])/'render_invariants.json'
                path.write_text(json.dumps(dict(steps=count,scoring_calls=ban.violations,renderer_gpu=2)))
                pipe.send((True,None));break
            else:raise ValueError(name)
            pipe.send((True,value))
    except BaseException:
        try:pipe.send((False,traceback.format_exc()))
        except (EOFError,BrokenPipeError):pass
        raise
    finally:
        if env is not None:env.close()
        pipe.close()

if __name__=='__main__':serve(int(sys.argv[1]))
