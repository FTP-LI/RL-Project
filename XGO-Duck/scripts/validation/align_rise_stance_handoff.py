"""Summarize all four complete runs, with measured step k and the target for k -> k+1."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[2]/'records/reports/rise-stance-handoff'
def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    st=dict(np.load(OUT/'sample.npz',allow_pickle=False))
    events=[];detail=[]
    for i,w in enumerate(st["world"]):
        h=int(st["entry"][i]);fields=dict(source=st["source"][i],role=st["role"][i],world=w,entry=h,passed=st["passed"][i])
        q=st["quaternion"][i].astype(float);a,b,c,d=q.T
        pitch=np.degrees(np.arcsin(np.clip(2*(a*c-b*d),-1,1)))
        tilt=np.degrees(np.arccos(np.clip(1-2*(b*b+c*c),-1,1)))
        v=st['angular_velocity'][i];speed=np.linalg.norm(v,axis=1)
        feet=st["original_feet"][i];head=st["head_contact"][i]
        both=feet.all(1);k=np.arange(101,551)
        rel=k-h
        signal=(rel>=24)&(rel<40)&both&~head&(pitch>0)&(v[:,1]>.30)
        def first(mask,n=1):
            ids=np.flatnonzero((rel[:451-n]>=0)&(np.convolve(mask.astype(int),np.ones(n),mode='valid')==n))
            return int(k[ids[0]]) if len(ids) else None
        if h>0:
            gap=first(~both)
            off='' if gap is None else ('both' if not feet[gap-101].any() else ('left' if not feet[gap-101,0] else 'right'))
            events.append(dict(**fields,first_speed_over_1=first(speed>1),first_gap=gap,lost=off,gap_60ms=first(~both,3),
                              pitch_screen=first(signal),head_return=first(head),pitch_at_600ms=round(float(pitch[h+30-101]),3),
                              stable_contact_until_550=1+int(k[np.flatnonzero(~both)[-1]]) if both[-1] else None))
        if w not in (439,404,672):continue
        for j in range(74,450):
            row=dict(**fields,k=k[j],relative_ms=20*rel[j] if h>0 else None,head=int(head[j]),left=int(feet[j,0]),right=int(feet[j,1]),
                angle_deg=tilt[j],pitch_deg=pitch[j],speed=speed[j],pitch_rate=v[j,1],yaw_rate=v[j,2],screen=int(signal[j]))
            for col in [4,13]:
                row[st['names'][col]+'_target']=st['target'][i,j,col];row[st['names'][col]+'_angle']=st['joint'][i,j,col]
            detail.append(row)
    save('events.csv',events);save('aligned.csv',detail)
    result=dict(count=len(events),screened=sum(e['pitch_screen'] is not None for e in events),passed=sum(int(e['passed']) for e in events),
        screened_passed=sum(int(e['passed']) for e in events if e['pitch_screen'] is not None),sha256=hashlib.sha256((OUT/'sample.npz').read_bytes()).hexdigest())
    print(result)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
