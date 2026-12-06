"""Image-only door appearance estimate fitted to annotated demonstration views."""
import cv2
import numpy as np
from pathlib import Path

def descriptor(rgb,patch):
    rgb=np.ascontiguousarray(rgb)
    _,_,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(rgb,patch,cv2.TM_CCOEFF_NORMED))
    # Crop the appliance front and the area into which its door swings.
    crop=cv2.getRectSubPix(rgb,(95,90),(float(x-7),float(y+12)))
    gray=cv2.cvtColor(cv2.resize(crop,(32,30),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY).astype('float32')/255.
    return np.concatenate((gray.ravel(),np.diff(gray,axis=0).ravel(),np.diff(gray,axis=1).ravel()))

class DoorAppearance:
    def __init__(self):
        d=np.load(Path(__file__).resolve().parents[1]/'door_rgb.npz')
        self.patch=d['patch'];self.w=d['coef'];self.intercept=float(d['intercept'])
    def probability(self,rgb):
        score=np.dot(descriptor(rgb,self.patch),self.w)+self.intercept
        return float(1./(1.+np.exp(-np.clip(score,-60,60))))

def evidence_text(probability):
    label='open' if probability>=.5 else 'closed'
    return f'Main-camera visual estimate: the microwave door appears {label} (RGB probability of open: {probability:.2f}). This estimate uses only the camera image.'

def inject_evidence(messages,probability):
    marker='\nCurrent observation:'
    for message in messages:
        if message.get('role')=='user':
            for item in message['content']:
                if item.get('type')=='text' and marker in item['text']:
                    item['text']=item['text'].replace(marker,'\n'+evidence_text(probability)+marker,1)
                    return messages
    raise ValueError('Missing current-observation marker')
