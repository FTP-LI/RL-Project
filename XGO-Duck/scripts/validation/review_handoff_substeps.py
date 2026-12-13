"""Maximum absolute differences between two native replays of the very same two packets."""
from review_online_second_dwell import ROOT,read,verified,table
import numpy as np
OUT=ROOT/"records/reports/online-handoff-snapshot"
def main():
    node=read(ROOT/"project.json")["goal_execution"]["handoff_substeps"]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    meta=read(path)
    assert meta["learning_updates"]==0
    cfg=read(verified(ROOT/node["protocol"],node["protocol_sha256"]))
    arms=[]
    for name,b in meta["branches"].items():
        with np.load(verified(path.parent/name/"substeps.npz",b["substeps_sha256"])) as z:
            arms.append(dict(z))
    a,b=arms
    assert a["target"].shape==(10,896,14)
    for k in ("before_qpos","before_qvel"):np.testing.assert_array_equal(a[k][0],b[k][0])
    np.testing.assert_array_equal(a["target"],b["target"])
    for k,v in a.items():assert v.shape==b[k].shape and np.isfinite(v).all() and np.isfinite(b[k]).all()
    names=cfg["walking"]["joint_names"]
    summary=[];trace=[]
    for w in [316,672,677]:
        for i in range(10):
            def diff(key,first=0):
                return abs(a[key][i,w,first:]-b[key][i,w,first:])
            q=diff("qpos",7)
            j=int(q.argmax())
            x=dict(world=w,ms=4*(i+1),target_rad=float(diff("target").max()),
                drive_delta=float(diff("before_ctrl").max()),actuator_nm=float(diff("qfrc_actuator",6).max()),
                constraint_nm=float(diff("qfrc_constraint",6).max()),joint_rad_s=float(diff("qvel",6).max()),
                joint_rad=float(q[j]),largest_joint=names[j] if q[j]>0 else "",head_bw=float(diff("loads")[1]),
                left_bw=float(diff("loads")[2]),right_bw=float(diff("loads")[3]))
            trace.append(x)
        print(w,[(r["ms"],r["largest_joint"],"%.2g"%r["joint_rad"],"%.2g"%r["actuator_nm"],"%.2g"%r["constraint_nm"]) for r in trace[-10:-5]])
    table(OUT/"substeps.csv",trace)
    for i in range(10):
        diff=lambda key,lo:abs(a[key][i,:,lo:]-b[key][i,:,lo:]).max(axis=1)
        summary.append(dict(ms=4*(i+1),targets_different=int((diff("target",0)>0).sum()),
                            drive_different=int((diff("before_ctrl",0)>0).sum()),
                            actuator_different=int((diff("qfrc_actuator",6)>0).sum()),
                            constraint_different=int((diff("qfrc_constraint",6)>0).sum()),
                            joint_difference_above_1e_5=int((diff("qpos",7)>1.e-5).sum()),
                            peak_joint_difference_rad=float(diff("qpos",7).max())))
    table(OUT/"substep-counts.csv",summary)
    print((OUT/"substep-counts.csv").read_text())
if __name__=="__main__":main()
