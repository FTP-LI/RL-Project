"""Check the isolated neck change against both stored repeat controls in the measured head window."""
import csv,json
import numpy as np
from score_roll_midturn_forces import ROOT,pitch

def main():
    reports=ROOT/"records/reports/roll-midturn-neck-ablation-resume"
    reports.mkdir(exist_ok=True)
    arms=("original-a","original-b","zero-neck-offset")
    joined={};summary={};proof=None
    for arm in arms:
        stage="roll-midturn-neck-ablation-resume" if arm==arms[-1] else "roll-midturn-solved-loads"
        folder=ROOT/"records/evaluations"/stage/"selected-repeat"/arm
        result=json.loads((folder/"result.json").read_bytes())
        assert result["guard"] is None and result["steps"]==525
        if proof is None:proof=result["snapshot_sha256"]
        assert result["snapshot_sha256"]==proof
        if arm==arms[-1]:
            delivery=json.loads((folder/"neck-delivery.json").read_bytes())
            assert len(delivery["controls"])==5 and all(r["different"]>0 for r in delivery["controls"])
        with np.load(folder/"solver-window.npz") as z:
            t=z["elapsed_ms"]; interval=(t>540)&(t<=640)
            assert interval.sum()==100
            head=z["normal_bw"][interval,:,1]
            angular=np.rad2deg(np.maximum((pitch(z["after"][interval])-pitch(z["before"][interval])+np.pi)%(2*np.pi)-np.pi,0.))
        joined[arm]={w:dict(admitted=int(w in result["admitted"]),head_loaded_ms=int((head[:,w]>.01).sum()),
             head_impulse_bw_ms=float(head[:,w].sum()),head_supported_rotation_deg=float((angular[:,w]*(head[:,w]>.01)).sum())) for w in result["entered"]}
        summary[arm]=dict(entered=len(joined[arm]),landed=len(result["landed"]),admitted=len(result["admitted"]),
                          command_admission=result["command_admission"])
    assert joined[arms[0]].keys()==joined[arms[1]].keys()==joined[arms[2]].keys()
    fields=next(iter(joined[arms[0]].values())).keys()
    rows=[]
    for w in joined[arms[0]]:
        row={"world":w}
        for arm in arms:row.update({arm+"_"+k:v for k,v in joined[arm][w].items()})
        for k in fields:
            if k!="admitted":row["vs_repeats_"+k]=joined[arms[2]][w][k]-.5*(joined[arms[0]][w][k]+joined[arms[1]][w][k])
        rows.append(row)
    with (reports/"head-support-pairs.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    diffs={k:float(np.median([r["vs_repeats_"+k] for r in rows])) for k in fields if k!="admitted"}
    summary.update(paired_median=diffs,snapshot_sha256=proof,learning_updates=0)
    (reports/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
