"""Locate the full recovery criterion in saved traces, separately from the 2 ms contact event."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
read=lambda p:json.loads(p.read_text(encoding='utf8'))
def audit():
    cfg=read(ROOT/'configs/experiments/getup_head_edge.json');d=ROOT/cfg['record']
    src=ROOT/cfg['saved_contact_fork']['record']
    ids=read(ROOT/'project.json')['goal_execution']['getup_head_edge']['worlds']
    c=cfg['environment']['criteria'];dt=c['step_dt'];lo=c['nominal_height_m']-c['height_tolerance_m'];hi=c['nominal_height_m']+c['height_tolerance_m']
    def longest(mask):
        k=np.flatnonzero(np.diff(np.r_[False,mask,False]))
        return int((k[1::2]-k[::2]).max()) if len(k) else 0
    def summarize(folder):
        with np.load(folder/'prefix.npz') as z:
            prefix={k:z[k] for k in ('height','quaternion','active','angular_velocity','original_feet')}
        result={}
        for role in ('original-first','original-repeat','contact-knee'):
            with np.load(folder/role/'suffix.npz') as z:
                t={k:np.concatenate((v,z[k])) for k,v in prefix.items()}
            q=t['quaternion'];angle=np.degrees(np.arccos(np.clip(1-2*np.sum(q[...,1:3]**2,axis=-1),-1,1)))
            rr={}
            for w in ids+[798,344]:
                # At row 136 the state has completed 137 controls. Row 549 is 11 s.
                a=angle[136:550,w];h=t['height'][136:550,w];upright=a<=c['tilt_max_deg']
                rr[w]=dict(fork_tilt=float(a[0]),min_tilt_after_fork=float(a.min()),terminal_tilt=float(a[-1]),
                           terminal_height=float(h[-1]),time_inside_tilt_s=dt*int(upright.sum()),
                           longest_inside_tilt_s=dt*longest(upright),time_inside_height_s=dt*int(((h>=lo)&(h<=hi)).sum()))
            result[role]=rr
        return result
    out=ROOT/'records/reports/getup-head-edge/recovery-window.json'
    with np.load(src/'prefix.npz') as z:
        q=z['quaternion'];tilt=np.rad2deg(np.arccos(np.clip(1-2*np.sum(q[...,1:3]**2,axis=-1),-1,1)))
    pre={}
    for w,matched in ((297,798),(677,344)):
        diff=tilt[99:137,w]-tilt[99:137,matched];hit=diff>=5
        first=np.flatnonzero(hit[:-1]&hit[1:])
        inside=np.flatnonzero(tilt[99:137,matched]<=c['tilt_max_deg'])
        pre[w]=dict(matched=matched,first_two_controls_5deg=int(first[0])+100 if len(first) else None,
                    ref_first_inside_deg15_before_fork=int(inside[0])+100 if len(inside) else None,
                    control_tilts={k:[float(tilt[k-1,w]),float(tilt[k-1,matched])] for k in (100,112,118,122,126,130,137)})
    result=dict(pre_fork=pre,start_control=137,end_control=550,tilt_limit_deg=c['tilt_max_deg'],required_hold_s=c['hold_seconds'],
                previous_snapshot_trial=summarize(src),current=summarize(d))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':audit()

