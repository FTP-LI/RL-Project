"""Separate the two feet's horizontal force couple from the net horizontal push."""
import csv,json
import numpy as np
from compare_world216_entry import ROOT,verified

STAGE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports"/STAGE
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def main():
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    with (OUT/"last-100ms.csv").open() as f:cases=list(csv.DictReader(f))
    table=[]
    for role in col["late_fork"]:
        br=col["branches"][role];sub=src.parent/role
        with np.load(verified(sub/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            control=z["control"];dt=z["dt"];ids=z["worlds"].tolist()
            c=z["contacts"].astype(float);active=np.arange(c.shape[2])[None,None,:]<z["count"][:,:,None]
            xy=c[:,:,:,1:3]-z["com"][:,:,None,:2];force=c[:,:,:,4:6];free=c[:,:,:,9];fz=c[:,:,:,6]
        arm=[];forces=[];normal=[];foot_torque=[]
        for idx in (2,3):
            mask=active&(c[:,:,:,0]==idx);weights=mask*fz;load=weights.sum(axis=2)
            normal.append(load);arm.append((xy*weights[:,:,:,None]).sum(axis=2)/np.maximum(load[:,:,None],1e-15))
            forces.append((force*mask[:,:,:,None]).sum(axis=2))
            foot_torque.append(((cross2(xy,force)+free)*mask).sum(axis=2))
        double=(normal[0]>1e-5)&(normal[1]>1e-5)
        combined=foot_torque[0]+foot_torque[1]
        couple=np.where(double,.5*cross2(arm[0]-arm[1],forces[0]-forces[1]),0.)
        push=np.where(double,cross2(.5*(arm[0]+arm[1]),forces[0]+forces[1]),0.)
        internal=np.where(double,combined-couple-push,0.)
        single=np.where(double,0.,combined)
        np.testing.assert_allclose(combined,couple+push+internal+single,atol=1e-10)
        for r in cases:
            if r["role"]!=role:continue
            j=ids.index(int(r["world"]));sel=(control>=int(r["first_control"]))&(control<=int(r["last_control"]))
            def integral(t):return 1000*np.dot(t[sel,j],dt[sel,j])
            total=integral(combined);expected=float(r["left_mNms"])+float(r["right_mNms"])
            np.testing.assert_allclose(total,expected,atol=1e-6)
            table.append(dict(role=role,reference=r["reference"],world=r["world"],complete=r["complete"],
                double_ms=1000*sum(dt[sel,j]*double[sel,j]),total_foot_mNms=total,two_foot_couple_mNms=integral(couple),
                net_push_mNms=integral(push),local_contact_mNms=integral(internal),single_foot_mNms=integral(single)))
    with (OUT/"two-foot-couple.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    for r in table:
        if r["world"]==r["reference"]:print(r["role"],r["world"],*[round(r[k],3) for k in ("double_ms","total_foot_mNms","two_foot_couple_mNms","net_push_mNms","single_foot_mNms")])


if __name__=="__main__":main()
