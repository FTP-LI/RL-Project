"""Show actual contact points and horizontal force vectors at the same handoff age."""
import csv
import json
import numpy as np
from matplotlib.lines import Line2D
from score_standing_yaw_wrench import ROOT,OUT,STAGE,verified
from render_getup_self_contact_physical import apply_figure_style,plt
from roll_metrics import rotation


def main():
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    role="first-support-a";branch=col["branches"][role]
    with (OUT/"matched-before-miss.csv").open() as stream:pairs=list(csv.DictReader(stream))
    groups=sorted({int(r["reference"]) for r in pairs if r["role"]==role})
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(len(groups),3,figsize=(9,3*len(groups)),sharex=True,sharey=True,layout="constrained",squeeze=False)
    colors=("#5c6266","#946eaa","#146699","#b6602b")
    keyframes=[]
    with np.load(verified(src.parent/role/"standing-wrench.npz",branch["standing_wrench_sha256"])) as z:
        ids=z["worlds"].tolist();controls=z["control"];contact=z["contacts"];centre=z["com"];q=z["qpos"];counts=z["count"]
        for i,w in enumerate(groups):
            rs=[r for r in pairs if r["role"]==role and int(r["reference"])==w]
            worst=max((r for r in rs if int(r["peer"])==w),key=lambda r:abs(float(r["left_impulse_nms"])+float(r["right_impulse_nms"])))
            relative=int(worst["relative_ms"]);k=int(worst["control"]);axis=ids.index(w)
            indices=np.flatnonzero(controls==k)
            def foot_yaw(t):
                data=contact[t,axis,:counts[t,axis]];keep=np.isin(data[:,0],(2,3));f=data[keep]
                return abs((np.cross(f[:,1:4]-centre[t,axis],f[:,4:7])[:,2]+f[:,9]).sum())
            substep=int(np.argmax([foot_yaw(t) for t in indices]))
            for j,peer in enumerate((w,404,428)):
                row=next(r for r in rs if int(r["peer"])==peer and int(r["relative_ms"])==relative)
                k=int(row["control"]);t=np.flatnonzero(controls==k)[substep];axis=ids.index(peer)
                points=contact[t,axis,:counts[t,axis]];R=rotation(q[t,axis,3:7]);forward=R[:2,0]/np.linalg.norm(R[:2,0]);basis=np.array([forward,[-forward[1],forward[0]]])
                ax=axes[i,j];ax.set_aspect("equal");ax.scatter(0,0,marker="+",color="black",s=90)
                for point in points:
                    g=int(point[0]);xy=1000*basis@(point[1:3]-centre[t,axis,:2]);force=basis@point[4:6]
                    ax.scatter(*xy,s=10+8*point[6],color=colors[g]);ax.quiver(*xy,*force,angles="xy",scale_units="xy",scale=1/12,color=colors[g],width=.009)
                ax.set_title(f"World {peer} | {relative:+} ms interval")
                ax.set_xlim(-115,115);ax.set_ylim(-115,115)
                if i==len(groups)-1:ax.set_xlabel("Trunk forward (mm)")
                if j==0:ax.set_ylabel("Trunk left (mm)")
                keyframes.append(dict(reference=w,world=peer,control=k,substep=substep,contacts=int(counts[t,axis])))
    handles=[Line2D([],[],marker="o",color=c,lw=0,label=s) for c,s in zip(colors,("Other","Head","Left foot","Right foot"))]
    fig.legend(handles=handles,loc="outside lower center",ncol=4)
    fig.savefig(OUT/"floor-force-map.png",dpi=145);plt.close(fig)
    (OUT/"force-map-frames.json").write_text(json.dumps(dict(arrow_scale_mm_per_newton=12,frames=keyframes)))


if __name__=="__main__":main()
