"""Recount physical stability at 4 ms and verify only the selected hip changes on the fork packet."""
import csv,json
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/getup-front-edge-hip-training"

def summarize(p,unchanged):
    with np.load(p) as z:
        a=z["measurements"];q=z["qpos"]
        h,l,r=(3,4,5) if unchanged else (2,3,4)
        upright=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
        quat=q[:,3:7].astype(float);quat/=np.linalg.norm(quat,axis=1,keepdims=True)
        cos=np.clip(abs((quat[:-1]*quat[1:]).sum(axis=1)),0,1)
        speed=np.r_[np.inf,2*np.arccos(cos)/.004]
        stable=(a[:,h]<=.01)&(a[:,l]>=.1)&(a[:,r]>=.1)&(abs(q[:,2]-.139158)<=.02)&(upright<=15)&(speed<=1)
        fail=np.flatnonzero(~stable);ending=len(stable)-1-fail[-1] if len(fail) else len(stable)
        edges=np.flatnonzero(np.diff(np.r_[False,stable,False].astype(int)))
        best=max((e-b for b,e in zip(edges[::2],edges[1::2])),default=0)
        moved=0 if unchanged else int(np.sum(abs(z["changes"][:,-1])>3e-5))
        first=None if unchanged else z["targets"][0].copy()
        return dict(physics_samples=len(a),ending_slow_ms=int(ending*4),longest_slow_ms=int(best*4),
            final_tilt_deg=float(upright[-1]),changed_controls=moved,trace_sha256=sha(p)),first

def main(out=OUT):
    rows=[]
    allocation=out.name=="getup-knee-capacity-training"
    cases=[(1262,47),(1263,174),(1262,109),(1263,121)]
    if allocation:cases.extend([(1262,133),(1263,406)])
    for seed,world in cases:
        folder=out/f"seed-{seed}-world-{world}"
        rec=json.loads((folder/"receipt.json").read_bytes())
        assert rec["seed"]==seed and rec["world"]==world and rec["entry"] is not None
        if allocation:
            captured=json.loads((folder/"entry.json").read_bytes());assert rec["entry_source"]=="disk" and rec["entry_proof"]==captured["entry_proof"]
        if not rec["triggered"]:
            stats,_=summarize(folder/"unmodified.npz",True)
            rows.append(dict(seed=seed,world=world,role="hip-only-no-knee-event" if allocation else "unmodified",fork_control=None,**stats))
            continue
        first={}
        for role in ("original-a","original-b","front-hip"):
            stats,first[role]=summarize(folder/(role+".npz"),False)
            assert stats["changed_controls"]==rec["arms"][role]["changed_controls"]
            assert stats["physics_samples"]==5*(551-rec["fork_control"])
            rows.append(dict(seed=seed,world=world,role=role,fork_control=rec["fork_control"],**stats))
        np.testing.assert_allclose(first["original-a"],first["original-b"],atol=2e-5,rtol=0)
        changed=np.flatnonzero(abs(first["front-hip"]-first["original-a"])>3e-5)
        assert len(changed)<=1 and set(changed).issubset({3,12} if allocation else {2,11})
    with (out/"results.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for r in rows: print(r["seed"],r["world"],r["role"],r["ending_slow_ms"],r["changed_controls"])
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--compare-horizon",action="store_true")
    parser.add_argument("--allocation",action="store_true")
    args=parser.parse_args();main(OUT.with_name("getup-knee-capacity-training") if args.allocation else OUT.with_name("getup-front-edge-horizon-training") if args.compare_horizon else OUT)
