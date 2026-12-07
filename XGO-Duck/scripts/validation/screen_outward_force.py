"""Check each proposed brake against a recorded physical state and the next delivered original target."""
import csv
import numpy as np
from review_ground_reaction import ROOT,geometry,read
from review_path_window import OUT
from getup_outward_force import OutwardForce


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    config=dict(model=model,names=cfg["walking"]["joint_names"],limits=np.asarray(cfg["environment"]["joint_limits"]))
    rows=[]
    for path in sorted(OUT.glob("seed-*/receipt.json")):
        case=read(path)
        for role in ("original-a","original-b"):
            policy=OutwardForce(config)
            with np.load(path.parent/(role+".npz")) as z:q=z["qpos"];a=z["measurements"];target=z["targets"]
            with np.load(path.parent/(role+"-ground.npz")) as z:pts=z["points"];off=z["offsets"];v=z["qvel"]
            found=[]
            for i in range(min(len(q)-5,250)):
                policy.observe(int(a[i,0]),a[i,2:5],a[i,5],a[i,6])
                if i%5!=4:continue
                k=i//5;cmd=target[k+1].copy()
                event=policy.adjust(int(a[i,0])+1,q[i],v[i],target[k],cmd,pts[off[i]:off[i+1]],True)
                if event:found.append((4*(i+1),event))
            rows.append(dict(world=case["world"],role=role,packets=len(found),first_ms=found[0][0] if found else "",
                first_gap_mm=1000*found[0][1][3] if found else "",first_delta_bw=found[0][1][2] if found else "",
                first_joint=config["names"][found[0][1][0]] if found else "",first_target_rad=found[0][1][4] if found else ""))
    assert len(rows)==12
    with (OUT/"outward-force-screen.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":main()
