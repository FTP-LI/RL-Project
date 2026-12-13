"""Check an actor with the same observation and one input restored, without simulation."""
from analyze_walk_speed_tracking import ROOT,OUT,RAW,ROLES,CFG,read,digest,table
import numpy as np
import onnxruntime as ort

def main():
    cfg=read(CFG);p=ROOT/cfg["reference"]
    assert digest(p)==cfg["reference_sha256"]
    plan=read(p)["seven_command"]
    out=[]
    for key,arm,names,steps,col in [("official","forward-0135",["forward"],[1326,1340],48),("official","forward-014",["forward"],[1326,1340],48),("base","lateral-022",["strafe-left","strafe-right"],[1125],49),("base","lateral-028",["strafe-left","strafe-right"],[1125],49)]:
        info=plan["policies"][key];p=ROOT/info["model"]
        assert digest(p)==info["model_sha256"]
        options=ort.SessionOptions();options.intra_op_num_threads=1
        session=ort.InferenceSession(str(p),options,providers=["CPUExecutionProvider"])
        def infer(x):
            return np.concatenate([session.run(None,{"obs":row[None]})[0] for row in x])
        for role in ROLES:
            for k in steps:
                test=RAW/role/arm/f"readback-{k}.npz"
                if not test.exists():continue
                with np.load(test) as b,np.load(RAW/role/"original-a"/test.name) as a:
                    for name in names:
                        ids=np.array(plan["groups"][name]);ids=ids[b["mode"][ids]==2]
                        x=b["actor_input"][ids].copy()
                        old=x.copy();old[:,col]=a["actor_input"][ids,col]
                        assert np.all(np.sum(old!=x,axis=1)==1)
                        y=infer(x);identical=infer(old)
                        err=float(np.max(abs(y-b["raw"][ids])))
                        assert err<2e-5,err
                        delta=abs(y-identical).max(axis=1)
                        out.append(dict(role=role,arm=arm,command=name,control=k,column=col,worlds=len(ids),original_input=float(old[0,col]),candidate_input=float(x[0,col]),
                                        max_export_error=err,changed_actors=int((delta>1e-5).sum()),median_raw_change=float(np.median(delta))))
    table(OUT/"counterfactual.csv",out)
    for row in out:print(row["role"],row["command"],row["control"],row["changed_actors"],row["max_export_error"])
if __name__=="__main__":main()
