"""Verify contact-weighted roll progress on both full-route branches without changing the task."""
import csv
import numpy as np
from roll_landing_latch import RollLandingLatch
from roll_metrics import rotation
from analyze_walk_speed_tracking import ROOT,read,digest,table,ROLES
OUT=ROOT/'records/reports/roll-forward-shortfall'
FOCUS=[94,461,82,725,768]
def main():
    n=read(ROOT/'project.json')['goal_execution']['walk_stance_route']
    for k in ['protocol','collection']:assert digest(ROOT/n[k])==n[k+'_sha256']
    plan=read(ROOT/n['protocol']);ledger=read(ROOT/n['collection'])
    directory=ROOT/plan['record']
    src=OUT.parent/'walk-stance-route'
    with (src/'handoff.csv').open() as f:old={(v['role'],int(v['world'])):v for v in csv.DictReader(f)}
    details=[];summaries=[];worlds=[];groups=[];samples={}
    for role in ROLES:
        b=ledger['branches'][role]
        records=[]
        for block in b['chunks']:
            if block['last']<600 or block['first']>700:continue
            f=directory/role/block['file']
            assert digest(f)==block['sha256']
            with np.load(f) as z:
                i=(z['control']>=600)&(z['control']<=700)
                records.append({k:z[k][i] for k in ('control','quaternion','head_quaternion','ground_contact','head_contact','foot_contact','active','height','head_penetration_m','joint_envelope_ok','angular_velocity','qpos')})
        tr={k:np.concatenate([part[k] for part in records]) for k in records[0]}
        np.testing.assert_array_equal(tr['control'],np.arange(600,701))
        gate=RollLandingLatch(plan['roll_route']['roll']['criteria'],896)
        assert abs(np.rad2deg(gate.low)-330)<1e-6
        fields=[]
        for t in range(101):
            gate.advance({k:v[t] for k,v in tr.items()})
            fields.append((np.rad2deg(gate.angle),np.rad2deg(gate.supported),gate.finished.copy()))
        angle,supported,finished=map(np.stack,zip(*fields))
        dy=np.diff(angle,axis=0,prepend=angle[:1])
        airborne=np.where(~tr['ground_contact'],np.maximum(dy,0),0)
        lateral=abs(rotation(tr['quaternion'].reshape(-1,4))[:,2,1]).reshape(angle.shape)
        fraction=np.clip((.866-lateral)/.366,0,1)
        side=np.maximum(dy,0)*tr['ground_contact']*(1-fraction**2*(3-2*fraction))
        np.testing.assert_allclose(np.cumsum(dy-airborne-side,0),supported,atol=1e-7)
        eff=np.minimum(angle,supported)
        samples[role]=tr['qpos'][:,FOCUS]
        for cohort in ('forward','all'):
            for result in ('admitted','angle'):
                members=[w for w in range(896) if old[role,w]['phase']==result and (cohort=='all' or old[role,w]['command']==cohort)]
                for t in range(1,61):
                    groups.append(dict(role=role,cohort=cohort,result=result,scenes=len(members),k=t+600,
                        airborne=int((~tr['ground_contact'][t,members]).sum()),lost_deg=airborne[t,members].sum()))
        for w in range(896):
            label=old[role,w]
            if label['phase']=='before_roll':continue
            peak=int(np.argmax(eff[:,w]))
            loss=airborne[:peak+1,w]
            first=next((600+i for i in range(101) if finished[i,w]),None)
            row=dict(role=role,world=w,command=label["command"],result=label["phase"],loss625=airborne[25,w],air625=int(not tr["ground_contact"][25,w]),head624=int(tr["head_contact"][24,w]),head625=int(tr["head_contact"][25,w]),onset=label["onset"],
                first_crossing=first,peak_k=600+peak,peak_effective=eff[peak,w],angle_at_peak=angle[peak,w],
                ungrounded=loss.sum(),lateral=side[:peak+1,w].sum(),unsupported_before_650=airborne[:51,w].sum(),
                effective650=eff[50,w],after650=eff[peak,w]-eff[50,w])
            worlds.append(row)
            if w not in FOCUS:continue
            assert abs(eff[peak,w]-float(label['effective']))<1e-6
            summaries.append(row)
            for t in range(101):
                details.append(dict(role=role,world=w,k=t+600,delta=dy[t,w],ungrounded=airborne[t,w],lateral=side[t,w],
                    angle=angle[t,w],effective=eff[t,w],ground=int(tr['ground_contact'][t,w]),head=int(tr['head_contact'][t,w]),
                    left=int(tr['foot_contact'][t,w,0]),right=int(tr['foot_contact'][t,w,1]),pitch_rate=tr['angular_velocity'][t,w,1]))
            print(role,w,600+peak,round(eff[peak,w],3),round(loss.sum(),3),round(row["lateral"],3),[(600+i,round(float(loss[i]),2)) for i in np.flatnonzero(loss>1e-6)])
    table(OUT/'cohorts.csv',groups)
    table(OUT/'summary.csv',summaries);table(OUT/'steps.csv',details);table(OUT/'worlds.csv',worlds)
    if not (OUT/'cases.npz').exists():np.savez_compressed(OUT/'cases.npz',worlds=FOCUS,**samples)
    with np.load(OUT/'cases.npz') as z:
        for k in ROLES:np.testing.assert_array_equal(z[k],samples[k])

if __name__=='__main__':main()
