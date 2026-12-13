"""Replay the original landing conditions on recorded frames. No policy or simulation updates."""
from analyze_walk_speed_tracking import ROOT,OUT,sources,table,read,digest,ROLES
from roll_landing_latch import RollLandingLatch
import numpy as np
from collections import Counter

def analyze(cfg,role,source,ledger=None):
    folder=ROOT/cfg["record"]/role
    names={w:c for c,ids in cfg["seven_command"]["groups"].items() for w in ids}
    fields=("control","active","quaternion","head_quaternion","height","angular_velocity",
            "ground_contact","head_contact","foot_contact","head_penetration_m","joint_envelope_ok","roll_phase","mode")
    chunks=[]
    for first in range(501,1101,100):
        file=folder/f"trace-{first:04}-{first+99:04}.npz"
        if ledger:
            branch=ledger["branches"][role]
            assert digest(file)==next(t["sha256"] for t in branch["chunks"] if t["first"]==first)
        with np.load(file) as z:
            take=(z["control"]>=600)&(z["control"]<=1050)
            chunks.append({f:z[f][take] for f in fields})
    tr={f:np.concatenate([c[f] for c in chunks]) for f in fields}
    np.testing.assert_array_equal(tr["control"],np.arange(600,1051))
    ids=np.flatnonzero((tr["mode"][0]==1)&(tr["roll_phase"][0]==1))
    latch=RollLandingLatch(cfg["roll_route"]["roll"]["criteria"],len(ids))
    data=[]
    for i,k in enumerate(tr["control"]):
        state={f:tr[f][i,ids] for f in fields if f!="control"}
        latch.advance(state)
        data.append([v.copy() for v in (latch.angle,latch.supported,latch.intact,latch.finished,latch.dwell,latch.seen_head)])
    angle,supported,intact,finished,dwell,head=map(np.stack,zip(*data))
    angle,supported=np.rad2deg(angle),np.rad2deg(supported)
    np.testing.assert_array_equal(latch.first_ready>=0,(tr["roll_phase"][:,ids]==2).any(0))
    results=[]
    def first(mask):
        return 600+int(mask.argmax()) if mask.any() else None
    if role==ROLES[0]:
        i=int(np.flatnonzero(ids==775).item())
        # Keep contact and attitude separate so a reader can recalculate every credited increment.
        from roll_metrics import rotation
        lateral=np.abs(rotation(tr["quaternion"][:,775])[:,2,1])
        factor=np.clip((.866-lateral)/(.866-.5),0,1)
        weight=factor**2*(3-2*factor)
        window=[]
        for j,k in enumerate(tr["control"]):
            if latch.first_ready[i]>=0 and j>latch.first_ready[i]:break
            delta=angle[j,i]-angle[max(j-1,0),i]
            on=bool(tr["ground_contact"][j,775])
            credit=supported[j,i]-supported[max(j-1,0),i]
            np.testing.assert_allclose(credit,delta if delta<0 else delta*weight[j]*on,atol=1e-7,rtol=0)
            window.append(dict(source=source,control=int(k),seconds=round(.02*j,2),ground=int(on),
                angle_deg=angle[j,i],weighted_deg=supported[j,i],increment_deg=delta,counted_deg=credit,
                lost_air=max(0.,delta)*(not on),lost_tilt=max(0.,delta)*(1.-weight[j])*on,
                tilt_weight=weight[j],credited=int(finished[j,i]),hold=int(dwell[j,i])))
        if ledger:table(OUT.parent/"walk-speed-route"/("775-"+source+".csv"),window)
        end=int(np.argmax(supported[:,i]))
        print(source,"775",end+600,angle[end,i],supported[end,i],first(finished[:,i]),window[-1]["hold"],
              [(v,round(sum(row[v] for row in window[:end+1]),4)) for v in ("lost_air","lost_tilt")])
        print([(row["control"],round(row["lost_air"],2)) for row in window[:end+1] if row["lost_air"]>1])
    for i,w in enumerate(ids):
        if latch.first_ready[i]>=0:continue
        broken=first(~intact[:,i])
        reason=[]
        if broken is not None:
            j=broken-600
            if not tr["active"][j,w]:reason.append("inactive")
            if not tr["joint_envelope_ok"][j,w]:reason.append("joint")
            if tr["head_penetration_m"][j,w]>latch.depth_limit:reason.append("depth")
            if angle[j,i]>390 or angle[j,i]<-30:reason.append("angle")
        else:
            reason=["head-contact" if not head[-1,i] else "angle-progress" if not finished[-1,i] else "hold"]
        results.append(dict(source=source,role=role,command=names[w],world=w,first_break=broken,
            break_cause="+".join(reason) or "start",head_step=first(head[:,i]),finish_step=first(finished[:,i]),
            peak_deg=round(float(angle[:,i].max()),3),peak_supported_deg=round(float(supported[:,i].max()),3),
            best_hold=int(dwell[:,i].max()),required=latch.hold,final_deg=round(float(angle[-1,i]),3)))
    print(source,role,len(ids),len(results),Counter(r["break_cause"] for r in results))
    return results

def main():
    node=read(ROOT/"project.json")["goal_execution"]["walk_speed_route"]
    for k in ("protocol","collection"):assert digest(ROOT/node[k])==node[k+"_sha256"]
    old,raw=sources()
    new,trial=read(ROOT/node["protocol"]),read(ROOT/node["collection"])
    rows=[]
    for role in ROLES:
        for cfg,src,ledger in ((old,"original",raw),(new,"trial",trial)):
            if ledger["branches"][role]["controls"]>=1100:
                rows.extend(analyze(cfg,role,src,ledger))
    table(OUT.parent/"walk-speed-route"/"landing.csv",rows)
if __name__=="__main__":main()
