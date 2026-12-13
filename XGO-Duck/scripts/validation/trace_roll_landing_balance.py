"""Split effective angle at step 646. Recompute complete runs and verify matched repeats separately."""
from analyze_walk_speed_tracking import ROOT,ROLES,table,read,digest
from roll_landing_latch import RollLandingLatch
import numpy as np,csv
OUT=ROOT/'records/reports/roll-landing-balance'
def rows(p):return list(csv.DictReader(p.open()))
def main():
    g=read(ROOT/'project.json')['goal_execution']
    key=g['walk_stance_route']
    for f in ('protocol','collection'):assert digest(ROOT/key[f])==key[f+'_sha256']
    plan=read(ROOT/key['protocol']);ledger=read(ROOT/key['collection'])
    names={w:name for name,ids in plan['seven_command']['groups'].items() for w in ids}
    ref={(r['role'],int(r['world'])):r for r in rows(OUT.parent/'roll-forward-shortfall/worlds.csv')}
    node=g['roll_neck_support_step']
    assert digest(ROOT/node['comparison'])==node['comparison_sha256']
    data=read(ROOT/node['comparison'])
    allrows=[];profiles=[];summary=[];foot=[]
    for role in ROLES:
        for branch in ('full','control-a','control-b'):
            if branch=='full':
                folder=ROOT/plan['record']/role
                b=ledger['branches'][role]
                blocks=[]
                for chunk in b['chunks']:
                    if chunk['first']>700 or chunk['last']<600:continue
                    f=folder/chunk['file'];assert digest(f)==chunk['sha256']
                    with np.load(f) as blob:
                        sel=(blob['control']>=600)&(blob['control']<=700)
                        blocks.append({n:blob[n][sel] for n in ('control','angular_velocity','head_contact','ground_contact','foot_contact','height','quaternion','head_quaternion','active','head_penetration_m','joint_envelope_ok','mode','roll_phase')})
                t={n:np.concatenate([b[n] for b in blocks]) for n in blocks[0]}
                np.testing.assert_array_equal(t['control'],np.arange(600,701))
                gate=RollLandingLatch(plan['roll_route']['roll']['criteria'],896)
                trace=[]
                for i in range(101):
                    gate.advance({n:v[i] for n,v in t.items()})
                    trace.append([np.rad2deg(gate.angle),np.rad2deg(gate.supported),gate.finished.copy()])
                angle,support,done=(np.stack(v)[24:] for v in zip(*trace))
                initial=(t['mode'][0]==1)&(t['roll_phase'][0]==1)
                feet=t['foot_contact'][24:];head=t['head_contact'][24:];ground=t['ground_contact'][24:]
                gyro=t['angular_velocity'][24:];q=t['quaternion'][24:]
                assert digest(folder/'hip.npz')==b['hip_sha256']
                onset=np.load(folder/'hip.npz')['onset']
            else:
                folder=ROOT/'records/evaluations/roll-neck-support-step'/role/branch
                proof=data['results'][role]['source'][branch]
                for k in ('response','hip'):assert digest(folder/(k+'.npz'))==proof[k]
                with np.load(folder/'response.npz') as tr:
                    q=tr['qpos'][:,:,3:7]
                    angle,support,done,gyro,ground,head,initial=[tr[n] for n in ('angle','supported','finished','gyro','ground','head','initial')]
                onset=np.load(folder/'hip.npz')['onset']
            eff=np.minimum(angle,support)
            air=np.maximum(0,np.diff(angle,axis=0))*(~ground[1:])
            pose=np.rad2deg(np.arccos((1-2*(q[:,:,1:3]**2).sum(2)).clip(-1,1)))
            # For k624 replays only total and head contact are archived, so never infer individual feet.
            if branch=='full':
                for i in range(17,36):
                    for f in (False,True):
                        select=initial&(done[-1]==f)
                        left,right=feet[i].T
                        foot.append(dict(role=role,k=i+624,done=int(f),n=select.sum(),none=(select&~ground[i]).sum(),
                            other=(select&ground[i]&~(left|right)).sum(),left=(select&left&~right).sum(),right=(select&right&~left).sum(),
                            both=(select&left&right).sum(),head=(select&head[i]).sum(),median_pitch=np.median(gyro[i,select,1])))
            cohort=[]
            for w in np.flatnonzero(initial):
                peak=np.argmax(eff[22:,w])+22
                gap=max(0,330-eff[peak,w])
                if branch=='full':
                    expected=ref[role,w]
                    assert (expected['result']=='admitted')==bool(done[-1,w])
                    assert abs(float(expected['peak_effective'])-eff[peak,w])<1e-5
                z=dict(role=role,branch=branch,world=w,group=names[w],done=int(done[-1,w]),gap=gap,
                    effective641=eff[17,w],angle646=angle[22,w],effective646=eff[22,w],
                    missing_to641=angle[17,w]-eff[17,w],missing642_646=air[17:22,w].sum(),
                    lost_steps=' '.join(str(i+625) for i in range(17,22) if not ground[i+1,w]),
                    effective649=eff[25,w],effective650=eff[26,w],gain646=eff[peak,w]-eff[22,w],gain650=eff[peak,w]-eff[26,w],
                    peak=eff[peak,w],peak_k=peak+624,onset=onset[w],pitch646=gyro[22,w,1],pitch649=gyro[25,w,1],pitch650=gyro[26,w,1],
                    tilt649=pose[25,w],both649=int(feet[25,w].all()) if branch=='full' else '',
                    ready649=int(feet[25,w].all() and pose[25,w]<=15 and gyro[25,w,1]>0) if branch=='full' else '')
                cohort.append(z)
            for f in (0,1):
                group=[x for x in cohort if x['done']==f]
                entry=dict(role=role,branch=branch,done=f,n=len(group),air=sum(x['missing642_646']>0 for x in group),
                    early=sum(x['onset']==650 for x in group),**{key:np.median([x[key] for x in group]) for key in
                        ('angle646','effective646','missing_to641','missing642_646','pitch646','pitch649','pitch650','gain646','gain650','peak')})
                summary.append(entry)
            for x in cohort:
                x['vs_median']=x['effective646']+summary[-1]['gain646']
                if not x['done'] and branch=='full':
                    for i in range(17,77):
                        w=x['world']
                        profiles.append(dict(role=role,world=w,k=i+624,left=int(feet[i,w,0]),right=int(feet[i,w,1]),head=int(head[i,w]),ground=int(ground[i,w]),
                            angle=angle[i,w],eff=eff[i,w],pitch=gyro[i,w,1],tilt=pose[i,w],onset=x['onset']))
            allrows.extend(cohort)
    for name,record in [('worlds',allrows),('summary',summary),('feet',foot),('examples',profiles)]:table(OUT/(name+'.csv'),record)
    print('Verified',len(allrows),len(profiles))
if __name__=='__main__':main()
