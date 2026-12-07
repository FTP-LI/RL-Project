"""Verify the fork, actual command transmission, point sums and front-foot load response on matched simulations."""
import argparse,csv,json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/"records/reports/getup-pressure-share"
ROLES=("original-a","original-b","pressure-share")


def main(partial=False,planar=False,patch=False):
    planar=planar or patch
    folder=OUT.with_name("getup-pressure-patch") if patch else OUT.with_name("getup-pressure-planar") if planar else OUT
    roles=ROLES[:2]+(("contact-patch-pressure" if patch else "planar-pressure-share" if planar else ROLES[-1]),)
    cases=sorted(folder.glob("seed-*/receipt.json"))
    if not partial:assert len(cases)==6
    evidence=[];rows=[];impulses=[]
    for path in cases:
        info=json.loads(path.read_bytes());case=path.parent;k=info["fork_control"]
        commands={};poses={};loads={};points={};settle={}
        for role in roles:
            with np.load(case/(role+".npz")) as z:
                a=z["measurements"];q=z["qpos"];cmd=z["targets"];changes=z["changes"]
            mask=a[:,0]>=k;prefix=int((~mask).sum())
            poses[role]=q[:prefix];commands[role]=cmd;loads[role]=a[mask,3:5]
            quat=q[:,3:7].astype(float);quat/=np.linalg.norm(quat,axis=1)[:,None]
            ang=np.r_[np.inf,2*np.arccos(np.clip(abs((quat[1:]*quat[:-1]).sum(1)),0,1))/.004]
            good=(a[:,2]<=.01)&(a[:,3:5].min(1)>=.1)&(abs(a[:,5]-.139158)<=.02)&(a[:,6]<=15)&(ang<=1)
            settle[role]=4*(len(good)-1-np.flatnonzero(~good)[-1])
            assert prefix==5*(k-300)
            if "common_prefix_physics_samples" in info:assert prefix==info["common_prefix_physics_samples"]
            with np.load(case/(role+"-solved-points.npz")) as z:
                pts=z["points"];offset=z["offsets"];clk=z["control"];np.testing.assert_array_equal(clk,a[mask,0])
            assert offset[0]==0 and offset[-1]==len(pts)
            sums=np.array([[pts[s:e,4][pts[s:e,0]==kind].sum() for kind in (2,3)] for s,e in zip(offset,offset[1:])])
            np.testing.assert_allclose(sums,loads[role],atol=3e-6,rtol=3e-6)
            if role==roles[-1]:candidate_changes=changes
        idx=prefix//5
        for role in roles[1:]:
            np.testing.assert_array_equal(poses[role],poses[ROLES[0]])
            np.testing.assert_array_equal(commands[role][:idx],commands[ROLES[0]][:idx])
        record=dict(seed=info["seed"],world=info["world"],fork=k,prefix_samples=prefix,
                    actual_packets=len(candidate_changes),original_a_ms=settle[ROLES[0]],original_b_ms=settle[ROLES[1]],candidate_ms=settle[roles[2]])
        if planar:
            physical_delta=np.max(abs(commands[roles[-1]]-commands[roles[0]]),axis=1)
            active=np.flatnonzero(physical_delta>3e-5)
            if len(active):
                assert active[0]==idx
                first_side=candidate_changes[0,2] if len(candidate_changes) and candidate_changes[0,0]==k else None
                if first_side is None:
                    with np.load(case/"original-a.npz") as original:
                        original_changes=original["changes"]
                    assert original_changes[0,0]==k
                    first_side=original_changes[0,2]
                record["first_front"]=("left","right")[int(first_side)]
                record["first_between_arm_delta_rad"]=np.max(abs(commands[roles[-1]][idx]-commands[roles[0]][idx]))
                for orig in roles[:2]:assert np.max(abs(commands[roles[-1]][idx]-commands[orig][idx]))>3e-5
        if len(candidate_changes) and not planar:
            start,j,side,shift,missing,diff=candidate_changes[0];assert int(start)==k
            for role in ROLES[:2]:
                delta=commands[roles[-1]][idx]-commands[role][idx]
                np.testing.assert_allclose(delta[int(j)],diff,atol=3e-5)
                assert abs(delta).max()>3e-5
            record.update(first_front=("left","right")[int(side)],requested_transfer_bw=shift,first_joint_delta_rad=diff)
        if "first_front" in record:
            side=("left","right").index(record["first_front"])
            for n in range(min(50,len(loads[ROLES[0]]))):
                for role in roles:
                    force=loads[role][n];total=force.sum()
                    rows.append(dict(seed=info["seed"],world=info["world"],ms=4*(n+1),role=role,
                        first_front_foot=record["first_front"],front_bw=force[int(side)],rear_bw=force[1-int(side)],
                        front_share=force[int(side)]/total if total>=.1 else ""))
            for n in (5,10,25,50):
                for role in roles:
                    force=loads[role][:n];den=float(force.sum())
                    if len(force)==n and den>0:
                        impulses.append(dict(seed=info["seed"],world=info["world"],role=role,window_ms=4*n,
                            foot=record["first_front"],front_impulse_bw_s=float(force[:,side].sum())*.004,
                            front_impulse_fraction=float(force[:,side].sum())/den))
        evidence.append(record)
    for name,data in (("branch-verification",evidence),("front-load-response",rows),("front-impulse-windows",impulses)):
        if data:
            keys=list(dict.fromkeys(k for r in data for k in r))
            with (folder/(name+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    print(evidence)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");p.add_argument("--planar",action="store_true");p.add_argument("--patch",action="store_true");main(**vars(p.parse_args()))
