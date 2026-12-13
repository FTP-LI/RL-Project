"""Separate force measured in each packet from contacts sampled at its end."""
import numpy as np
from analyze_walk_speed_tracking import ROOT,table
OUT=ROOT/'records/reports/roll-switch-support'
RAW=ROOT/'records/evaluations'/OUT.name
def main():
    frame=[];prefix=dict(np.load(RAW/'approach.npz'))
    for tag in ('timer-a','timer-b','event'):
        t=dict(np.load(RAW/tag/'response.npz'))
        for w in [782,196,750]:
            for k in range(660,816):
                j=k-686;start=j<0
                src=prefix if start else t;i=k-660 if start else j
                q=src['qpos'][i if start else i+1,w]
                load=t['force'][10*j:10*j+10,w].mean(0) if 0<=j<20 else ['','']
                frame.append(dict(arm=tag,world=w,k=k,left=int(src['feet'][i,w,0]),right=int(src['feet'][i,w,1]),
                    tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))),gyro=np.linalg.norm(src['gyro'][i,w]),
                    head_yaw=q[int(t['joint'])],dwell='' if start else t['dwell'][j,w],first100=int(not start and t['dwell'][j,w]>=100),
                    left_bw=load[0],right_bw=load[1]))
    table(OUT/'support.csv',frame)
if __name__=='__main__':main()
