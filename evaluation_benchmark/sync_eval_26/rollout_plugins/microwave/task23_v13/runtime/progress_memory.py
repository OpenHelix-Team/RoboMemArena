"""Report commanded motion and observed finger response. Model choices remain unrestricted."""
import json
import numpy as np

class ProgressMemory:
    def __init__(self):
        self.prompt=''
        self.items=[]
        self.previous=None
        self.last_command=0
        self.close_height=None
        self.grip_opened=False
        self.last_hint=''
        self.motion=None

    def mark(self,label,reason):
        if label not in self.items:
            self.items.append(label)
            self.last_hint=reason

    def observe(self,public,action,prompt,motion):
        pos=public['robot0_eef_pos']
        fingers=public['robot0_gripper_qpos']
        width=abs(float(fingers[0]-fingers[1]))
        if prompt!=self.prompt:
            self.prompt=prompt
            self.close_height=None
            self.grip_opened=False
            self.previous=None
            self.last_command=0
            self.last_hint=''
        if self.previous is not None:
            prev_width,prev_z=self.previous
            if self.last_command<0 and width>prev_width:
                self.grip_opened=True
                if self.close_height is not None and (prompt.startswith('place ') or 'microwave' in prompt):
                    self.mark(prompt,'The fingers reopened after a closing command during this primitive.')
            if self.last_command>0 and width<prev_width and self.close_height is None:
                self.close_height=float(pos[2])
            if (self.close_height is not None and self.last_command>0 and
                pos[2]>self.close_height and pos[2]>prev_z and
                (prompt.startswith('place ') or (prompt.startswith('pick ') and self.grip_opened))):
                name='pick '+prompt.split(' ',1)[1]
                self.mark(name,'The wrist moved upward with a closing gripper command.')
        self.motion=motion
        self.previous=(width,float(pos[2]))
        self.last_command=float(action[-1])

    def inject(self,messages):
        block='Completed-subtasks feature JSON: '+json.dumps(dict(type='completed_subtasks',count=len(self.items),items=self.items),separators=(',',':'))
        if self.motion:
            m=self.motion
            state='closing' if self.last_command>0 else 'opening'
            block+=(f"\nRuntime controller state: the last accepted model command was '{self.prompt}'. "
                    f"The controller has executed reference action {m['index']+1} of {m['length']} for this command. "
                    f"The latest finger command is {state}. ")
            if self.prompt.startswith('place '):
                block+=('The release part of this placement motion has been commanded. ' if m['released']
                        else 'The release part of this placement motion has not yet been commanded. ')
            if m['at_end']:
                block+=f"The controller is holding still at the end-pose for '{self.prompt}'. "
            block+='Use the visual observation to decide the current executable primitive.'
        for msg in messages:
            if msg.get('role')=='user':
                for item in msg['content']:
                    if item.get('type')=='text' and '\nCurrent observation:' in item['text']:
                        item['text']=item['text'].replace('\nCurrent observation:','\n'+block+'\nCurrent observation:',1)
                        return messages
        raise ValueError('Missing observation marker')
