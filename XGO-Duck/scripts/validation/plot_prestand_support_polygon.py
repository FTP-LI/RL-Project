"""Illustrate the two archived failures at the earliest shared pre-standing footprint crossing."""
import csv
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from figure_style import apply_figure_style
from check_development_support_polygon import nearest_hull,ROOT,OUT,geometry,read_window,read,ForwardSupportFeedback


def main():
    role="early-first"
    with (OUT/"actual-target-change.csv").open() as f:gates={int(r["world"]):int(r["first_ready"]) for r in csv.DictReader(f) if r["role"]==role and r["first_ready"]}
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"];source=ROOT/node["collection"];raw=read(source,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    kin=ForwardSupportFeedback(m,np.asarray(raw["qpos_joint_addresses"]),cfg["walking"]["joint_names"]);d=kin.data
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig,axes=plt.subplots(1,2,figsize=(8.4,4.2),layout="constrained")
    for ax,w in zip(axes,(176,677)):
        k=gates[w]-3
        z=read_window(source.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),[w],k,k,("qpos","qvel","head_contact","original_feet"))
        assert not z["head_contact"][0,0]
        d.qpos[:]=z["qpos"][0,0];d.qvel[:]=z["qvel"][0,0];mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        front=d.xmat[kin.root].reshape(3,3)[:2,0].copy();front/=np.linalg.norm(front);axes2=np.array([front,[-front[1],front[0]]])
        c=d.subtree_com[kin.root];capture=d.subtree_linvel[kin.root,:2]*np.sqrt(c[2]/abs(m.opt.gravity[2]))@axes2.T*1000
        pts=[]
        for side,(active,mesh,g) in enumerate(zip(z["original_feet"][0,0],kin.vertices,kin.geoms)):
            if not active:continue
            p=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];p=(p[p[:,2]<=.001,:2]-c[:2])@axes2.T*1000
            if len(p):ax.scatter(*p.T,s=9,label=("Left foot","Right foot")[side],color=("#1974a1","#578638")[side]);pts.extend(p)
        pts=np.asarray(pts);outline=pts[ConvexHull(pts).vertices]
        ax.fill(*outline.T,alpha=.13,color="#28758b",label="Support polygon")
        lower=pts.min(0);upper=pts.max(0);ax.add_patch(Rectangle(lower,*(upper-lower),fill=False,linestyle=":",edgecolor="#888"))
        near=nearest_hull(pts,capture);ax.plot(*np.stack([near,capture]).T,color="#ae4b27",lw=1.7)
        ax.scatter(*capture,s=57,marker="x",color="#ae4b27",label="Capture point")
        ax.scatter(0,0,s=21,color="#242424",label="COM")
        ax.set_title(f"Scene {w}  /  -60 ms");ax.set_xlabel("Forward from COM (mm)");ax.set_aspect("equal",adjustable="box")
    axes[0].set_ylabel("Left from COM (mm)");axes[1].legend(fontsize=7,loc="best")
    fig.savefig(OUT/"prestand-footprint.png",dpi=240);plt.close(fig)


if __name__=="__main__":main()
