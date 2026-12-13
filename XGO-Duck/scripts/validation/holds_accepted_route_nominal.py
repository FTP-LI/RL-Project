"""Distinguish an incomplete terminal hold from a failed handoff to the roll."""
from review_standing_transfer_repeatability import read,verified,ROOT,table
import numpy as np
OUT=ROOT/'records/reports/accepted-route-nominal'
def main():
    folder=ROOT/'records/evaluations'/OUT.name
    ledger=read(folder/'collection.json')
    rows=[]
    for role,b in ledger['branches'].items():
        entry=read(verified(folder/role/'pivot-journal/dwell-events.json',b['dwell_events_sha256']))
        for part in b['chunks']:
            if part['last']<401 or part['first']>600:continue
            with np.load(verified(folder/role/part['file'],part['sha256'])) as z:
                for w in [297,316,439,677]:
                    q=z['qpos'][:,w]
                    t=np.degrees(np.arccos((1-2*(q[:,4:6].astype(float)**2).sum(1)).clip(-1,1)))
                    rate=np.linalg.norm(z['angular_velocity'][:,w],axis=1)
                    left,right=z['original_feet'][:,w].T
                    ok=(t<=15)&(rate<=1)&(abs(z['height'][:,w]-.139158)<=.02)&left&right&z['joint_envelope_ok'][:,w]
                    step=next((a['control'] for a in entry.get(str(w),[]) if a['entry']),None)
                    for i,k in enumerate(z['control']):
                        if not 401<=k<=600:continue
                        rows.append(dict(role=role,world=w,entry=step,k=k,tilt=round(float(t[i]),5),
                            speed=round(float(rate[i]),6),height=q[i,2],left=int(left[i]),right=int(right[i]),head=int(z['head_contact'][i,w]),
                            joint=int(z['joint_envelope_ok'][i,w]),active=int(z['active'][i,w]),mode=int(z['mode'][i,w]),
                            stable=int(ok[i] and z['active'][i,w]),pre_roll=int(ok[i] and z['mode'][i,w]==1)))
    table(OUT/'holds.csv',sorted(rows,key=lambda x:(x['role'],x['world'],x['k'])))
    assert len(rows)==1600
if __name__=='__main__':main()
