"""Recompute the exact rollout phase machine on saved states and classify losses before command entry."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
from roll_stand_walk_sequence import Sequence,STATE_FIELDS,ROLL,FORWARD
import numpy as np
import csv
out=ROOT/'records/reports/route-prefix-audit'
def rows(f):
    with f.open(encoding="utf-8") as fh:return list(csv.DictReader(fh))
def phase(base,plan,ledger):
    task=plan['composition']
    assert (task['getup_to_stand_control'],task['roll_start_control'],task['roll_to_base_stand_control'],task['command_entry_control'])==(550,600,1100,1125)
    group={i:k for k,ids in plan['seven_command']['groups'].items() for i in ids}

    outcomes=[]
    for role in ROLES:
        folder=base/role
        machine=Sequence(plan['roll_route'])
        seq=machine.roll_latch
        index={v['file']:v['sha256'] for v in ledger['branches'][role]['chunks']}
        peak=np.zeros(896);geo=peak.copy();streak=peak.copy();stand=peak.copy()

        for path in sorted(folder.glob('trace-*.npz')):
            ix,end=map(int,path.stem.split('-')[1:])
            if ix>1125 or end<550:continue
            assert digest(path)==index[path.name]
            with np.load(path) as f:
                keys=(*STATE_FIELDS,"mode","roll_phase","control","qpos","roll_ready","base_stand_reads")
                t={name:f[name] for name in keys}
            for i,k in enumerate(t['control']):
                if not 550<=k<=1125:continue
                frame={a:t[a][i] for a in STATE_FIELDS}
                if k==600:entry=t['mode'][i]==1
                if 600<=k<=1100:frame["active"]=frame["active"]&entry
                if k<=1100:
                    machine.update(k-550,frame)
                    np.testing.assert_array_equal(machine.phase,t["roll_phase"][i],err_msg=str(k))
                    if k==600:joined=machine.phase==ROLL
                    if 600<=k<=1050:
                        geo=np.maximum(geo,np.rad2deg(seq.angle))
                        peak=np.maximum(peak,np.rad2deg(np.minimum(seq.supported,seq.angle)))
                        streak=np.maximum(streak,seq.dwell)
                    if k==1100:
                        ok=machine.phase==FORWARD
                        np.testing.assert_array_equal(ok,t["roll_ready"][i])
                else:
                    stand=np.where(machine.stable(frame)&ok,stand+1,0)
                    np.testing.assert_array_equal(stand,t["base_stand_reads"][i])
        admission=np.load(folder/'first-target-1125.npz')['mode']==2
        np.testing.assert_array_equal(admission,ok&(stand>=25))
        hip=np.load(folder/'hip.npz')['onset'] if (folder/'hip.npz').exists() else np.full(896,-1)
        failures=[]
        for w in range(896):
            if admission[w]:reason="admitted"
            elif not joined[w]:reason="before_roll"
            elif not seq.seen_head[w]:reason="head_sequence"
            elif not seq.finished[w]:reason="angle"
            elif machine.stand_at[w]<0:reason="hold"
            elif not ok[w]:reason="after_landing"
            else:reason="before_command"
            if reason!='admitted':failures.append(w)
            outcomes.append(dict(role=role,world=w,command=group[w],phase=reason,effective=peak[w],longest_hold=int(streak[w])))
    return outcomes

def main():
    ledger=read(ROOT/'project.json')['goal_execution']
    rise={(x['source'],x['role'],int(x['world'])):x for x in rows(out.parent/'walk-stance-route/rise.csv')}
    manifest=[];cases=[];blocks=[]
    for key,tag in [('online_standing_transfer','accepted'),('walk_stance_route','candidate')]:
        node=ledger[key]
        for name in ('protocol','collection','result'):
            assert digest(ROOT/node[name])==node[name+'_sha256']
        cfg,meta,res=[read(ROOT/node[name]) for name in ('protocol','collection','result')]
        base=ROOT/cfg["record"]
        assert digest(base/'initial.npz')==meta['initial_sha256']
        records=phase(base,cfg,meta)
        for role in ROLES:
            branch=meta['branches'][role];folder=base/role
            snapshot=digest(folder/'roll-entry-state.pt')
            assert snapshot==branch['full_snapshot_sha256']
            state=read(folder/'roll-snapshot.json')['physical']
            assert state['counters']==[600,3000]
            manifest.append(dict(source=tag,role=role,initial=meta['initial_sha256'],snapshot=snapshot,physical=state['state_sha256'],result=node['result_sha256']))
            pieces=[]
            for ch in branch['chunks']:
                if ch['last']<=1125:continue
                f=folder/ch['file']
                assert digest(f)==ch['sha256']
                with np.load(f) as z:pieces.append(z['velocity'][z['control']>1125,:,:2])
            vel=np.concatenate(pieces).astype(float)
            assert vel.shape==(1000,896,2)
            report=res['results'][role]
            for command,b in report['commands'].items():
                group=[x for x in records if x['role']==role and x['command']==command]
                score={x['world']:x['success'] for x in b['original_command_score']['episode_scores']}
                assert set(score)=={x['world'] for x in group if x['phase']=='admitted'}
                passed=0
                for x in group:
                    w=x['world'];y=rise[key,role,w]
                    end=score.get(w)
                    cause=x['phase']
                    if cause=='admitted':
                        cause='rise_deadline' if not int(y['passed']) else ('complete' if end else 'command')
                    passed+=cause=='complete'
                    cases.append(dict(source=tag,**x,requested=y['requested'],actual=y['actual'],rise=int(y['passed']),command_ok='' if end is None else int(end),result=cause))
                    if command in ('forward','strafe-left','strafe-right') and end is not None:
                        ax=0 if command=='forward' else 1
                        target=cfg['seven_command']['commands'][command][ax]
                        v=vel[:,w,ax].reshape(20,50).mean(1)*np.sign(target)
                        blocks.append(dict(source=tag,role=role,command=command,world=w,target=abs(target),**{f's{i+1:02d}':q for i,q in enumerate(v)}))
                assert passed==b['complete'],(key,role,command,passed,b['complete'])
            print(tag,role,report['complete'],snapshot[:12],flush=True)
    table(out/'snapshots.csv',manifest);table(out/'cases.csv',cases);table(out/'seconds.csv',blocks)
if __name__=='__main__':main()
