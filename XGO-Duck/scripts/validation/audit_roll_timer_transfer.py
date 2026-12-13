"""Keep the observer independent. Count how much was already decided before the actor changed."""
from pathlib import Path
import json,csv,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-timer-transfer'
OLD=OUT.parent/'roll-stance-amplitude'
RAW=ROOT/'records/evaluations'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    spec=read(ROOT/'configs/experiments/roll_timer_transfer.json')
    for p,h in spec['files'].items():assert sha(ROOT/p)==h
    cfg=read(ROOT/'configs/experiments/walk_speed_route.json')
    grp=cfg['seven_command']['groups']
    group={w:n for n,ids in grp.items() for w in ids}
    role='selected-first'
    old=read(OLD/'decision.json')
    packet=spec['snapshots'][spec['source']+'/'+role]
    jumps=[];obs=[];summary=[];ready={};checks={};start={};detail=[];plots=[]
    for arm in ('candidate-a','candidate-b','timer-a','timer-b'):
        timed=arm.startswith('timer')
        folder=RAW/(OUT.name if timed else OLD.name)/arm/role/'entry'
        assert not (folder/'stop.json').exists()
        proof={**read(folder/'proof.json'),**read(folder/'transfer.json')} if timed else old['proof'][arm]
        checks[arm]=proof
        for file,h in proof.items():assert sha(folder/file)==h,file
        assert read(folder/'start.json')['source']==packet
        for fn in ['restored.npz','start.npz']:
            for key,value in np.load(folder/fn).items():np.testing.assert_array_equal(value,start.setdefault((fn,key),value))
        rec=read(folder/'entry-file.json')
        assert rec['source']==packet and rec['sha256']==sha(folder/'command-entry.pt')
        l=dict(np.load(folder/'landing.npz'));t=dict(np.load(folder/'window.npz'))
        b=dict(np.load(folder/'boundary.npz'))
        np.testing.assert_array_equal(t['k'],np.arange(601,741))
        ok=ready[arm]=b['ready'];entry=l['entry']
        peak=np.minimum(t['angle'][:85],t['weighted'][:85]).max(0)
        early=entry&(peak>=330)
        assert (b['eligible']<=ok).all() and (ok<=l['landed']).all() and (l['landed']<=entry).all()
        assert rec['admission']=={k:int(ok[ids].sum()) for k,ids in grp.items()}
        if timed:
            swap=dict(np.load(folder/'switch.npz'))
            assert swap['k']==685
            np.testing.assert_array_equal(swap['initial'],entry)
            assert cfg['roll_route']['cross_model_bridge_controls']==0 and swap['history'][entry].all() and not swap['bridge'][entry].any()
            assert (swap['actor_input'][entry,34:48]==0).all()
            np.testing.assert_array_equal(t['actual'][85],swap['target'])
            z=dict(np.load(folder/'transfer.npz'))
            np.testing.assert_array_equal(z['k'],np.arange(680,816))
            np.testing.assert_array_equal(z['qpos'][:61],t['qpos'][79:140])
            assert z['head_penetration_m'][:,entry].max()<=.005
            steps=list(csv.DictReader((folder/'switch.csv').open()))
            assert [int(row['k']) for row in steps]==list(range(685,1100))
            assert sum(int(row['reset']) for row in steps)==int(entry.sum())
        summary.append(dict(arm=arm,entered=int(entry.sum()),early=int(early.sum()),done=int(l['done'].sum()),
            landed=int(l['landed'].sum()),ready=int(ok.sum()),eligible=int(b['eligible'].sum()),
            early_not_ready=int((early&~ok).sum()),late_ready=int((~early&ok).sum()),**rec['admission']))
        for w in range(896):
            jump=np.abs(t['actual'][85,w]-t['actual'][84,w])
            joint=cfg['walking']['joint_names'][int(jump.argmax())]
            if entry[w]:
                jumps.append(dict(arm=arm,world=w,joint=joint,jump_rad=jump.max(),gyro685=np.linalg.norm(t['angular_velocity'][84,w]),
                    gyro686=np.linalg.norm(t['angular_velocity'][85,w]),peak_gyro=np.linalg.norm(t['angular_velocity'][85:95,w],axis=-1).max()))
            obs.append(dict(arm=arm,world=w,group=group[w],entered=int(entry[w]),peak685=peak[w],dwell685=t['dwell'][84,w],
              done=int(l['done'][w]),landed=int(l['landed'][w]),ready=int(ok[w]),eligible=int(b['eligible'][w])))
        for j in range(79,140):
            q=t['qpos'][j,:,3:7];tilt=np.rad2deg(np.arccos((1-2*(q[:,1:3]**2).sum(1)).clip(-1,1)))
            gyro=np.linalg.norm(t['angular_velocity'][j],axis=-1)
            feet=t['foot_contact'][j].all(1)
            sel=early
            plots.append(dict(arm=arm,k=j+601,n=int(sel.sum()),gyro50=np.median(gyro[sel]),gyro95=np.percentile(gyro[sel],95),
                tilt50=np.median(tilt[sel]),tilt95=np.percentile(tilt[sel],95),gyro_high=int((sel&(gyro>1)).sum()),
                lost_feet=int((sel&~feet).sum()),dwell50=np.median(t['dwell'][j,sel])))
        print(summary[-1])
    scores={}
    for name in ['candidate','timer']:
        a,b=ready[name+'-a'],ready[name+'-b']
        subset=[v for v in summary if v['arm'].startswith(name)]
        scores[name]=dict(total=int(a.sum()+b.sum()),different=int((a^b).sum()),both=int((a&b).sum()),minimum=min(v[k] for k in grp for v in subset))
    x,y=scores.values()
    assert x==old['metrics']['candidate']
    passed=(y['total']>=max(x['total'],spec['minimum_total']) and y['different']<=min(x['different'],spec['maximum_discordant'])
            and y['minimum']>=spec['minimum_group'] and all(v['landed']>=812 and v['ready']>=852 for v in summary[2:]))
    table(OUT/'jumps.csv',jumps)
    table(OUT/'worlds.csv',obs);table(OUT/'summary.csv',summary);table(OUT/'timing.csv',plots)
    (OUT/'decision.json').write_text(json.dumps(dict(scores=scores,passed=passed,snapshot=packet,checks=checks,hardware_io=False,learning_updates=0),indent=2)+'\n')
    print(scores,passed)
if __name__=='__main__':main()
