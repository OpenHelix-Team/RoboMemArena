"""Rigid RGB template registration for the microwave housing."""
import cv2
import numpy as np

def match(image,patch,method):
    correlation=cv2.matchTemplate(np.ascontiguousarray(image),patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(correlation)
    dx=dy=angle=0.
    if method!='integer' and 0<x<correlation.shape[1]-1 and 0<y<correlation.shape[0]-1:
        def delta(a,b,c):
            denom=a-2*b+c
            return float(np.clip((a-c)/(2*denom),-0.5,0.5)) if denom < -1e-9 else 0.
        dx=delta(float(correlation[y,x-1]),float(correlation[y,x]),float(correlation[y,x+1]))
        dy=delta(float(correlation[y-1,x]),float(correlation[y,x]),float(correlation[y+1,x]))
    if method=='rigid':
        h,w=patch.shape[:2]
        roi=image[y:y+h,x:x+w]
        warp=np.eye(2,3,dtype=np.float32)
        try:
            _,warp=cv2.findTransformECC(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY),warp,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,50,1e-6))
            dx,dy=map(float,warp[:,2]);angle=float(np.arctan2(warp[1,0],warp[0,0]))
        except cv2.error:pass
    return np.array([x+dx,y+dy,angle,1.]),score
