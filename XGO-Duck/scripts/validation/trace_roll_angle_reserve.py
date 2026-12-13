"""Audit the two modes of lost support and the subsequent double-stance interval."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/roll-angle-reserve"
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rows):
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def main():
    totals=[];sites=[];clips={};evidence={}
    for role in ['selected-first','selected-repeat']:
        for arm in ['original-a','original-b','delayed-a','delayed-b']:
            reference=arm.startswith('original')
            if not reference and role!='selected-first':continue
            code="roll-head-load" if reference else "roll-pitch-window"
            name=arm.replace('delayed','candidate')
            b=ROOT/'records/evaluations'/code/name/role/'entry'
            q=ROOT/'records/reports'/code
            if role!='selected-first':q=q/role
            ledger=read(q/'decision.json')
            for fn in ('window.npz','landing.npz','support.npz','boundary.npz'):
                assert sha(b/fn)==ledger['proof'][name][fn]
            evidence[role+'/'+arm]=sha(q/'decision.json')
            t=dict(np.load(b/'window.npz'))
            enter=np.load(b/'landing.npz')['entry'];eligible=np.load(b/'boundary.npz')['ready']
            v=np.load(b/'support.npz')['force']
            peak=t['weighted'][45:70].max(0)
            loss=~t['ground_contact']
            for label,mask in [('admitted',eligible),('missed',enter&~eligible)]:
                ids=np.where(mask)[0];n=len(ids)
                totals.append(dict(role=role,arm=arm,group=label,n=n,below330=int((peak[mask]<330).sum()),
                    within3=int(((peak[mask]<330)&(peak[mask]>=327)).sum()),within6=int(((peak[mask]<330)&(peak[mask]>=324)).sum()),
                    losses624_631=int(loss[23:31,mask].sum()),losses642_646=int(loss[41:46,mask].sum()),
                    feet650=int(t["foot_contact"][49,mask].all(1).sum()),median_peak_step=np.median(t["angle"][45:65,mask].argmax(0)+646),
                    mean_peak=peak[mask].mean(),mean_geometric_peak=t["angle"][45:70,mask].max(0).mean()))
            for w in (206,236):
                clips[role+'_'+arm+'_'+str(w)]=t['qpos'][23:65,w]
                for i in range(23,65):
                    k=i+601;start=(k-621)*20
                    channels={}
                    if k<=646:
                        for j,label in enumerate(('whole','head','left','right')):
                            force=v[start:start+20,w,j]
                            channels[label+'_ms']=int((force>.01).sum())
                            channels[label+'_bw']=float(force.mean())
                            channels[label+'_next']=float(v[start+20,w,j])
                    sites.append(dict(role=role,arm=arm,world=w,k=k,ready=int(eligible[w]),ground=int(t['ground_contact'][i,w]),
                        feet=int(t['foot_contact'][i,w].sum()),angle=t['angle'][i,w],effective=t['weighted'][i,w],
                        lost_degrees=(t['angle'][i,w]-t['angle'][i-1,w])-(t['weighted'][i,w]-t['weighted'][i-1,w]),
                        pitch_rate=t["angular_velocity"][i,w,1],hip=(t["qpos"][i,w,9]-t["qpos"][i,w,18])/2,**channels))
    table('baseline.csv',totals);table('cases.csv',sites)
    np.savez_compressed(OUT/'cases.npz',**clips)
    (OUT/'sources.json').write_bytes((json.dumps(evidence,indent=2)+'\n').encode())
if __name__=='__main__':main()
