"""Visual trajectory tracking learned from Task23 demonstration states and actions."""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .door_registration import match as match_door

class DemoTracker:
    labels = {name:name.replace(' ','_') for name in ('open microwave','pick cream','place cream','pick popcorn','place popcorn','close microwave')}

    def __init__(self):
        self.data=np.load(Path(__file__).resolve().parents[1]/'demo_policy.npz')
        self.door=np.load(Path(__file__).resolve().parents[1]/'door_model.npz')
        self.label=''
        self.start=0

    def reset_primitive(self,tag,step,obs,image):
        patch=self.data[tag+'_patch']
        _,quality,_,pixel=cv2.minMaxLoc(cv2.matchTemplate(np.ascontiguousarray(image),patch,cv2.TM_CCOEFF_NORMED))
        target=np.array([*pixel,1.0]) @ self.data[tag+'_pixel_to_goal']
        if tag=='open_microwave':
            features,quality=match_door(image,self.door['patch'],str(self.door['method']))
            target=features @ self.door['coef']
            pixel=features[:2].tolist()
        goals=self.data[tag+'_goal_xy']
        distances=np.linalg.norm(goals-target,axis=1)
        selected=np.argsort(distances)[:5]
        weights=1/(distances[selected]+np.finfo(np.float32).eps)
        weights=weights/weights.sum()
        states=self.data[tag+'_states'][selected]
        self.pos=np.einsum('i,itj->tj',weights,states[:,:,:3])
        self.actions=np.einsum('i,itj->tj',weights,self.data[tag+'_actions'][selected])
        qs=Rotation.from_rotvec(states[:,:,3:6].reshape(-1,3)).as_quat().reshape(len(selected),-1,4)
        qs*=np.where(np.sum(qs*qs[:1],axis=-1,keepdims=True)<0,-1,1)
        self.rot=Rotation.from_quat(np.einsum('i,itj->tj',weights,qs))
        if tag=='open_microwave':
            # Translate the reference to the continuous RGB estimate rather than
            # limiting grasp location to the nearest recorded demonstration.
            closure=int(np.flatnonzero(self.actions[:,-1]>0)[0])
            self.pos[:,:2]+=target-self.pos[closure,:2]
        self.offset=obs['robot0_eef_pos']-self.pos[0]
        self.rot_offset=(Rotation.from_quat(obs['robot0_eef_quat'])*self.rot[0].inv()).as_rotvec()
        switch=np.flatnonzero(self.actions[:,-1]>0 if not tag.startswith('place_') else self.actions[:,-1]<0)
        self.handover=max(1,int(switch[0]))
        entry_key=tag+'_entry'
        self.entry_count=0
        entry_index=0
        if entry_key in self.data:
            count,reach,travel=self.data[entry_key]
            self.entry_count=int(count)
            window=slice(0,self.entry_count+1)
            width=abs(obs['robot0_gripper_qpos'][0]-obs['robot0_gripper_qpos'][1])
            demo_width=np.einsum('i,it->t',weights,np.abs(states[:,window,6]-states[:,window,7]))
            position_cost=np.linalg.norm(self.pos[window]-obs['robot0_eef_pos'],axis=1)/reach
            angle_cost=(self.rot[window]*Rotation.from_quat(obs['robot0_eef_quat']).inv()).magnitude()/np.pi
            finger_cost=np.abs(demo_width-width)/travel
            entry_index=int(np.argmin(position_cost**2+angle_cost**2+finger_cost**2))
            self.offset=np.zeros(3)
            self.rot_offset=np.zeros(3)
        self.start=step-entry_index
        return dict(tag=tag,entry_index=entry_index,match_quality=quality,pixel=list(pixel),selected=selected.tolist(),
                    weights=weights.tolist(),inferred_goal_xy=target.tolist())

    def apply(self,step,prompt,obs,original,to_element):
        tag=self.labels.get(' '.join(prompt.lower().replace('_',' ').split()))
        if not tag:
            self.label=''
            return original,None
        init=None
        if self.label!=tag:
            image=to_element(obs,prompt)['observation/image']
            init=self.reset_primitive(tag,step,obs,image)
            self.label=tag
        t=step-self.start
        i=min(t,len(self.pos)-1)
        # Remove initial-pose mismatch continuously before demonstrated finger closure/release.
        mix=max(0.,1-t/self.handover)
        xyz=self.pos[i]+mix*self.offset
        target_rot=Rotation.from_rotvec(mix*self.rot_offset)*self.rot[i]
        error_rot=(target_rot*Rotation.from_quat(obs['robot0_eef_quat']).inv()).as_rotvec()
        command=self.actions[i].copy()
        # Both the original synchronized VLA and the retrieved demonstrations
        # contribute feed-forward motion; the estimated reference supplies feedback.
        if t>=self.entry_count:
            command[:6]=0.5*(np.asarray(original[:6])+command[:6])
        if t>=len(self.pos):command[:6]=0.
        # Native OSC_POSE normalized action ranges are 0.05 m and 0.5 rad.
        command[:3]+=(xyz-obs['robot0_eef_pos'])/.05
        command[3:6]+=error_rot/.5
        if tag=='open_microwave' and t<len(self.pos) and self.door['neutral'][i] and command[-1]>0:
            # Across all source demonstrations the wrist command is exactly zero
            # here; permit passive motion while the fingers close on the handle.
            command[:6]=0.
        return np.clip(command,-1.,1.),init
