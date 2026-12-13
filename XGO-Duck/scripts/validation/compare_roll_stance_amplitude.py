"""Compare reversals after double stance. Entries and guard stops are kept separate."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def read(q):return json.loads(q.read_bytes())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def table(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
def audit(dest,role):
    out=ROOT/'records/reports'/dest
    if role!="selected-first":out=out/role
    cases=[];groups=[];stats=[];poses={}
    stages=['roll-stance-event','roll-hip-amplitude']
    if dest not in stages:stages.append(dest)
    if role!='selected-first':stages=[dest]
    for stage in stages:
        report=ROOT/'records/reports'/stage
        if role!="selected-first":report=report/role
        record=read(report/'decision.json')
        for name in ["candidate-a","candidate-b"]:
            if name not in record["proof"]:continue
            folder=ROOT/'records/evaluations'/stage/name/role/'entry'
            for n in ['hip.npz','window.npz']:assert record['proof'][name][n]==sha(folder/n)
            t=dict(np.load(folder/'window.npz'));a=dict(np.load(folder/'hip.npz'))
            onset=a['onset'];motor=abs(a["actual"]-a["before"])[:,:,0].max(0)
            for tag,m in [('early',onset==650),('late',onset>650)]:
                if not m.any():continue
                tilt=t["angular_velocity"][54:70,m,1].min(0)
                lost=(~t["foot_contact"][54:70,m].all(2)).sum(0)
                expected=.15 if stage=='roll-stance-event' or (tag=="late" and stage=='roll-stance-amplitude') else .30
                np.testing.assert_allclose(motor[m],expected,rtol=0,atol=2e-7)
                groups.append(dict(stage=stage,arm=name,group=tag,n=m.sum(),rad=expected,median_min_pitch_rad_s=np.median(tilt),mean_lost_double=lost.mean(),lost_eight=(lost>=8).sum(),mean_effective_peak=t['weighted'][49:70,m].max(0).mean()))
            for w in [628,196,206,236]:
                poses[stage+'_'+name+'_'+str(w)]=t["qpos"][:,w]
                for i in range(49,min(110,len(t['k']))):
                    cases.append(dict(stage=stage,arm=name,world=w,k=601+i,onset=onset[w],alpha=motor[w],head_mm=1000*t["head_z"][i,w],depth_mm=1000*t["head_penetration_m"][i,w],left=int(t['foot_contact'][i,w,0]),right=int(t['foot_contact'][i,w,1]),angle=t['angle'][i,w],effective=t['weighted'][i,w],pitch=t['angular_velocity'][i,w,1],hip=(t['qpos'][i,w,9]-t['qpos'][i,w,18])/2))
            print(stage,name,[(w,onset[w]) for w in [196,628]],flush=True)
    table(out/'by-onset.csv',groups);table(out/'response.csv',cases)
    np.savez_compressed(out/'comparison.npz',**poses)
if __name__=='__main__':audit(sys.argv[1],sys.argv[2])
