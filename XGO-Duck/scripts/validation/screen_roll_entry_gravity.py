"""Screen a causal three-sample gravity mean at roll entry against measured body orientation."""
import csv
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import read, sha
from roll_metrics import rotation
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/measured-rise-live-planning-route"

def main():
    live=ROOT/"records/evaluations/measured-rise-live-planning-route"
    old=(ROOT/read(ROOT/"project.json")["goal_execution"]["neck_contact_full_route"]["collection"]).parent
    summary=[];sets=[]
    for key,src,role in (("current",live,"selected-first"),("previous_a",old,"selected-first"),("previous_b",old,"selected-repeat")):
        ledger=read(src/"collection.json");cfg=read(src/"protocol.json",ledger["protocol_sha256"])
        branch=ledger["branches"][role];folder=src/role
        k=cfg["composition"]["roll_start_control"]
        path=folder/"pre-roll-standing.npz";assert sha(path)==branch["standing_sha256"]
        packet=next(b for b in branch["boundaries"] if b["control"]==k)
        assert sha(folder/packet["file"])==packet["sha256"]
        chunk=next(c for c in branch["chunks"] if c["last"]==k);assert sha(folder/chunk["file"])==chunk["sha256"]
        with np.load(folder/chunk["file"]) as tr:
            truth=-rotation(tr["quaternion"][-1])[:,2,:]
        with np.load(path) as z:
            history=z["actor_input"][-2:,:,3:6].copy()
            standing=z["mode"][-2:]
        with np.load(folder/packet["file"]) as z:
            obs=z["actor_input"];active=(z["mode"]==3)
            np.testing.assert_array_equal(z["observed"][active,3:6],obs[active,3:6])
        # Bank only prior valid standing observations. Require a near-unit gravity vector
        # on both prior frames (zero-filled policy rows do not measure gravity).
        valid=active & (np.linalg.norm(history,axis=-1)>.85).all(axis=0)
        filtered=obs[:,3:6].copy();filtered[valid]=(history[:,valid].sum(0)+obs[valid,3:6])/3
        for group,mask in (("all_roll_entrants",active),("eligible_history",valid),
                          ("five_forward_misses",np.isin(np.arange(len(active)),[94,206,304,779,876])&active)):
            now=np.linalg.norm(obs[mask,3:6]-truth[mask],axis=1)
            avg=np.linalg.norm(filtered[mask]-truth[mask],axis=1)
            summary.append(dict(release=key,group=group,worlds=int(mask.sum()),actually_filtered=int((valid&mask).sum()),
                mean_current=float(now.mean()),mean_filtered=float(avg.mean()),p95_current=float(np.percentile(now,95)),
                p95_filtered=float(np.percentile(avg,95)),improved_worlds=int((avg<now).sum())))
        for w in (94,206,304,779,876):
            sets.append(dict(release=key,world=w,eligible=bool(valid[w]),original_error=float(np.linalg.norm(obs[w,3:6]-truth[w])),
                filtered_error=float(np.linalg.norm(filtered[w]-truth[w]))))
    for name,rows in (("gravity-screen.csv",summary),("gravity-five-cases.csv",sets)):
        with (OUT/name).open("w",newline="") as f:
            out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for r in summary[::3]:print(r)
if __name__=="__main__":
    main()
