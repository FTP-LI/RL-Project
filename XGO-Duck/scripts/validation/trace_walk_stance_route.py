"""Recompute the exact rollout phase machine on saved states and classify losses before command entry."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
from roll_stand_walk_sequence import Sequence,STATE_FIELDS,ROLL,FORWARD
import numpy as np
out=ROOT/"records/reports/walk-stance-route"
base=ROOT/'records/evaluations'/out.name
def main():
    plan=read(base/'protocol.json')
    task=plan['composition']
    assert (task['getup_to_stand_control'],task['roll_start_control'],task['roll_to_base_stand_control'],task['command_entry_control'])==(550,600,1100,1125)
    group={i:k for k,ids in plan['seven_command']['groups'].items() for i in ids}
    ledger=read(base/'collection.json') if (base/'collection.json').exists() else None
    outcomes=[];detail=[]
    for role in ROLES:
        folder=base/role
        machine=Sequence(plan['roll_route'])
        seq=machine.roll_latch
        if ledger:index={v['file']:v['sha256'] for v in ledger['branches'][role]['chunks']}
        peak=np.zeros(896);geo=peak.copy();streak=peak.copy();stand=peak.copy()
        packets=[];pose=[]
        for path in sorted(folder.glob('trace-*.npz')):
            ix,end=map(int,path.stem.split('-')[1:])
            if ix>1125 or end<550:continue
            if ledger:assert digest(path)==index[path.name]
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
                        if k<=704:
                            packets.append((k,np.rad2deg(seq.angle.copy()),np.rad2deg(seq.supported.copy()),frame['ground_contact'].copy(),frame['foot_contact'].copy(),frame['head_contact'].copy(),frame['angular_velocity'][:,1].copy()))
                            pose.append(t['qpos'][i])
                    if k==1100:
                        ok=machine.phase==FORWARD
                        np.testing.assert_array_equal(ok,t["roll_ready"][i])
                else:
                    stand=np.where(machine.stable(frame)&ok,stand+1,0)
                    np.testing.assert_array_equal(stand,t["base_stand_reads"][i])
        admission=np.load(folder/'first-target-1125.npz')['mode']==2
        np.testing.assert_array_equal(admission,ok&(stand>=25))
        hip=np.load(folder/'hip.npz')['onset']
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
            outcomes.append(dict(role=role,world=w,command=group[w],phase=reason,onset=hip[w],geometric=geo[w],effective=peak[w],longest_hold=int(streak[w]),landing=machine.stand_at[w],forward_at=machine.forward_at[w],last_stand=int(stand[w])))
            if group[w]=='forward' and reason!='admitted':print(role,w,reason,round(peak[w],2),int(streak[w]),hip[w])
        np.savez_compressed(out/(role+"-misses.npz"),worlds=failures,poses=np.stack(pose)[:,failures])
        for k,a,b,g,feet,h,omega in packets:
            for w in failures:detail.append(dict(role=role,world=w,k=k,angle=a[w],effective=b[w],ground=int(g[w]),left=int(feet[w,0]),right=int(feet[w,1]),head=int(h[w]),pitch=omega[w]))
    table(out/'handoff.csv',outcomes);table(out/'misses.csv',detail)
if __name__=='__main__':main()
