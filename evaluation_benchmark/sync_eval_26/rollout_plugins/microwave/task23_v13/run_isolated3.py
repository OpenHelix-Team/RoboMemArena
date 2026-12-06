"""Task23 autonomous fixed-clock rollout. No scene predicates in the actor."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
from runtime.task23_actor import run_observation_episode
from runtime.progress_memory import ProgressMemory
from runtime.door_rgb import DoorAppearance,inject_evidence
import numpy as np
from runtime.online_control import ControlConfig


class Video:
    def __init__(self, out):
        self.writers = []
        self.paths = [out / 'main.mp4', out / 'wrist.mp4']
        self.count = 0
        for p in self.paths:
            w=cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 10, (256,256))
            if not w.isOpened():
                raise RuntimeError(f'Unable to encode {p}')
            self.writers.append(w)

    def write(self, main, hand, step, prompt, mode):
        for w,im in zip(self.writers,(main,hand)):
            assert im.shape==(256,256,3)
            w.write(cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
        self.count+=1

    def abort(self):
        for w in self.writers:w.release()

    def close(self,expected_frames):
        self.abort()
        assert self.count==expected_frames
        for p in self.paths:
            c=cv2.VideoCapture(str(p))
            assert int(c.get(cv2.CAP_PROP_FRAME_COUNT))==expected_frames and c.read()[0]
            c.release()
        return {'files':[str(p) for p in self.paths],'frames':self.count}


def main():
    root=Path(os.environ['OUT_ROOT'])
    src=Path(os.environ['TASKS2_26_BASE_EVAL_PY'])
    spec=importlib.util.spec_from_file_location('task23_official_sync',src)
    base=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=base
    spec.loader.exec_module(base)
    from isolation.renderer3 import RenderEnv
    base.ec._get_env_class = lambda: RenderEnv
    seed=int(os.environ['SEED'])
    base._seed_everywhere(seed)
    info=base.load_task_infos(Path(os.environ['TASK_CONFIG']))[23]
    args=base.BaseArgs()
    args.vlm_input_profile='fullvlm_256'
    args.vlm_use_wrist=True
    args.vlm_match_training_jpeg_roundtrip=False
    args.resize_size=256
    base._apply_vlm_input_profile(args)
    memory = ProgressMemory()
    appearance=DoorAppearance()
    class Planner(base.FullVlm26MemoryPlanner):
        def _build_messages(self,*args,**kwargs):
            messages=memory.inject(super()._build_messages(*args,**kwargs))
            rgb=np.asarray(args[2][-1])
            probability=appearance.probability(rgb)
            with (root/'door_rgb_evidence.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=int(self.step)-1,rgb_open_probability=probability))+'\n')
            return inject_evidence(messages,probability)
        def observe_public_action(self,public,action,prompt,motion):
            memory.observe(public,action,prompt,motion)
            return dict(items=list(memory.items),source=memory.last_hint,motion=motion)
        def reset_episode(self, **kwargs):
            super().reset_episode(**kwargs)
            self.default_subtask_prompt=self._current_subtask=''
        def predict_raw(self,step,frames):
            decoded=[]
            parse=base._parse_output_no_mapping
            def record(text,max_pos):
                decoded.append(text)
                return parse(text,max_pos)
            base._parse_output_no_mapping=record
            try:
                self.infer_sync(step,frames)
            finally:
                base._parse_output_no_mapping=parse
                self.default_subtask_prompt=self._current_subtask=''
            if len(decoded)!=1:raise RuntimeError('Missing raw VLM generation')
            return decoded[0]
    model=os.environ['VLM_CKPT']
    planner=Planner(base_model_dir=model,processor_model_dir=model,lora_path='none',instruction='',
        system_prompt=base.SYSTEM_PROMPT_MEMORY,prompt_profile='task1_kf5',n_recent=5,d_merge=6,k_max=0,
        use_keyframe_memory=True,max_new_tokens=256,device='cuda:0',logger=None,vlm_model_type='qwen3_vl',
        enable_thinking=False,crop_right_half=False,use_wrist=True,task_info=info)
    client=base.StableWebsocketClientPolicy('127.0.0.1',int(os.environ['PORT']),ping_interval=None,ping_timeout=None,close_timeout=30.)
    run_observation_episode(base,task_info=info,seed=seed,out=root/'episode',client=client,planner=planner,
        video=Video(root),config=ControlConfig(horizon=2000,prefix=5,vlm_interval=5),
        provenance={'policy_manifest':os.environ['AUTONOMOUS_MANIFEST'],'vlm_checkpoint':model},frame_args=args)

if __name__=='__main__':
    main()
