"""Paired same-world action distances with a single causal lateral gravity substitution."""
import csv,json
import numpy as np
import onnxruntime as ort
from compare_online_command_admission import STAGES
from compare_world216_entry import ROOT,verified


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    arms={};tested={};hashes=set()
    for stage in STAGES:
        n=nodes[stage];p=verified(ROOT/n["collection"],n["collection_sha256"])
        cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        ref=cfg["models"]["trained-solved-load-roll"];hashes.add(ref["model_sha256"])
        for role,b in json.loads(p.read_bytes())["branches"].items():
            if "command_entry_worlds" not in b:continue
            receipt,=(r for r in b["boundaries"] if r["control"]==600)
            with np.load(verified(p.parent/role/receipt["file"],receipt["sha256"])) as z:
                ids=set(np.flatnonzero(z["mode"]==3));x=z["actor_input"];raw=z["raw"]
            passed=set(b["command_entry_worlds"]);assert passed<=ids
            arms[stage,role]=ids,passed,raw
            if stage!=STAGES[-1]:continue
            with np.load(verified(p.parent/role/"pre-roll-standing.npz",b["standing_sha256"])) as z:
                hist=z["actor_input"][-20:,:,4]
            session_options=ort.SessionOptions();session_options.intra_op_num_threads=session_options.inter_op_num_threads=1
            session=ort.InferenceSession(str(verified(ROOT/ref["model"],ref["model_sha256"])),sess_options=session_options,providers=["CPUExecutionProvider"])
            infer=lambda a: session.run(None,{session.get_inputs()[0].name:a[None]})[0].reshape(-1)
            modified=x.copy();modified[:,4]=np.median(hist,axis=0)
            pred={}
            for w in ids:
                np.testing.assert_allclose(infer(x[w]),raw[w],rtol=0,atol=3e-5)
                pred[w]=infer(modified[w])
            tested[role]=pred
    assert len(hashes)==1
    rows=[]
    for role,pred in tested.items():
        ids,passed,raw=arms[STAGES[-1],role]
        for donor in STAGES[:-1]:
            donor_ids,donor_passed,original=arms[donor,role]
            for label,worlds in (("current-missed",ids-passed),("both-passed",passed)):
                ws=sorted(worlds&donor_passed)
                refs=original[ws];base=raw[ws]-refs;candidate=np.stack([pred[w] for w in ws])-refs
                for name,cols in (("head_yaw",[7]),("all_joints",list(range(14)))):
                    distances=[np.sqrt(np.mean(delta[:,cols]**2,axis=1)) for delta in (base,candidate)]
                    a,b=distances
                    rows.append(dict(role=role,earlier_success_source=donor,group=label,metric=name,
                                     worlds=len(ws),closer=int(np.sum(b<a)),original_mean_distance=float(a.mean()),
                                     filtered_mean_distance=float(b.mean())))
    dest=ROOT/"records/reports/standing-handoff-motion/entry-lateral-median-screen.csv"
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        if r["group"]=="current-missed":
            print(r)


if __name__=="__main__":
    main()
