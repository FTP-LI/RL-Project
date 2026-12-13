"""Compare snapshots before and after forward(). Do not confuse qacc with the next warm start."""
import numpy as np
from analyze_walk_speed_tracking import ROOT,table,read,dump,digest
STAGE="roll-boundary-77"
CFG=ROOT/"configs/experiments/roll_boundary_77.json"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
def pair(group,arms,role="selected-first"):
    spec=read(CFG)
    a,b=[RAW/n/role/"entry" for n in arms]
    data=[]
    for p in (a,b):
        assert read(p/"start.json")["source"]==spec["snapshots"][spec["source"]+"/"+role]
        if group=="sorted":
            rec=read(p/"diagnostic.json")
            assert rec["last"]==603 and not rec["scored"] and rec["boundary"]==digest(p/"boundary-read.npz")
        data.append(dict(np.load(p/"boundary-read.npz")))
    x,y=data
    for z in data:
        for n in (20,40):
            for key in ("qvel","qpos","qacc_warmstart"):
                for tag in ("before_refresh"+str(n),"after_refresh"+str(n),"pre"+str(n+1)):
                    np.testing.assert_array_equal(z["post"+str(n)+"_"+key],z[tag+"_"+key])
    rows=[]
    for i in range(1,61):
        tags=["post"+str(i)]
        if i in (20,40):tags+=["before_refresh"+str(i),"after_refresh"+str(i),"pre"+str(i+1)]
        for tag in tags:
            def v(z,k):return z[tag+"_"+k]
            def diff(k,index=0):
                a,b=[v(z,k)[index] for z in data]
                return float(np.max(abs(a-b)))
            def friction(z):
                idx=v(z,"row_type")==1
                ids=v(z,"row_id")[idx]
                assert sorted(ids)==list(range(6,20))
                return v(z,"row_frictionloss")[idx][np.argsort(ids)]
            def external(z):
                # Constraint contribution excluding joint friction. The bias term is not included.
                ids=v(z,"row_id");mask=v(z,"row_type")==1
                return v(z,"qfrc_constraint")[0,6:]-v(z,"row_force")[mask][np.argsort(ids[mask])]
            def canonical(z):
                return sorted((tuple(g),tuple(p),float(d),tuple(fr.flatten()),tuple(h)) for g,p,d,fr,h in zip(*(v(z,k) for k in ["geom","pos","dist","frame","efc_address"])))
            u,w=map(canonical,data)
            same=[c[:4] for c in u]==[c[:4] for c in w]
            rows.append(dict(group=group,event=tag,ms=i,contact_set_equal=int(same),changed_blocks=sum(c[4]!=d[4] for c,d in zip(u,w)) if same else None,
                qpos=diff("qpos"),velocity=diff("qvel"),omega=diff("qvel",(0,slice(3,6))),
                target=diff("target"),motor=diff("ctrl"),warm=diff("qacc_warmstart"),acc=diff("qacc"),free_acc=diff("qacc_smooth"),
                constraint=diff("qfrc_constraint"),joint_load=float(np.max(abs(external(x)-external(y)))),
                friction=float(np.max(abs(friction(x)-friction(y)))),velocity196=diff("qvel",1),velocity775=diff("qvel",2)))
    for key in ("omega","motor","target","friction","velocity196","velocity775"):
        print(group,key,next((v["ms"] for v in rows if v[key] and v["event"].startswith("post")),None))
    return rows
if __name__=="__main__":
    table(OUT/"probe.csv",pair("sorted",["sorted-p","sorted-q"]))
