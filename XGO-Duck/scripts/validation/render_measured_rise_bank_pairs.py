"""Compare two supine and two right-side training entries at identical native control steps."""
import argparse
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from screen_getup_terminal_height_reserve import ROOT, checked, geometry

def main():
    folder=ROOT/"records/reports/getup-portable-entry-bank"
    pairs=((1262,47),(1262,109),(1263,174),(1263,121))
    starts=[];traces=[]
    for seed,w in pairs:
        source=folder/f"seed-{seed}"
        record=json.loads((source/f"world-{w}.json").read_bytes())
        with np.load(source/f"world-{w}.npz") as z:
            q=z["qpos"][4::5];a=z["measurements"][4::5]
        np.testing.assert_array_equal(a[:,0],np.arange(175,551))
        starts.append(record["entry"]);traces.append((q,a))
    from kernel import apply_figure_style
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    apply_figure_style()
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True,sharey=True)
    for (seed,w),(_,a),ax in zip(pairs,traces,axes.flat):
        for j,label,color in ((3,"Head","#a84831"),(4,"Left foot","#286394"),(5,"Right foot","#288659")):
            ax.plot(a[:,0],a[:,j],label=label,color=color,linewidth=.9)
        ax.set(title=f"Seed {seed}, scene {w}",xlabel="Control step",ylabel="Ground force / body weight",ylim=(-.03,1.8))
        right=ax.twinx();right.plot(a[:,0],a[:,7],color="#333",linestyle=":",linewidth=1)
        right.set(ylim=(0,90),ylabel="Trunk tilt (deg)")
    axes[0,0].legend(fontsize=7)
    fig.savefig(folder/"entry-pairs.png",dpi=150)
    cfg_node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/cfg_node["protocol"],cfg_node["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance=.53;camera.elevation=-15
    writer=imageio_ffmpeg.write_frames(str(folder/"entry-pairs.mp4"),(768,448),fps=18,codec="libx264")
    writer.send(None)
    steps=np.unique(np.r_[np.arange(175,351,5),np.arange(351,441),np.arange(441,551,3),550])
    try:
        with mujoco.Renderer(model,width=384,height=176) as renderer:
            for k in steps:
                canvas=Image.new("RGB",(768,448),"#17252e");draw=ImageDraw.Draw(canvas)
                for pane,((seed,w),(q,a)) in enumerate(zip(pairs,traces)):
                    i=k-175;x=384*(pane%2);y=224*(pane//2)
                    data.qpos[:]=q[i];mujoco.mj_forward(model,data);camera.lookat[:]=(q[i,0],q[i,1],.1)
                    renderer.update_scene(data,camera=camera);canvas.paste(Image.fromarray(renderer.render()),(x,y+22))
                    pose="Supine" if pane<2 else "Right side"
                    draw.text((x+5,y+4),f"{pose} | Scene {w} | Step {k}",fill="white")
                    draw.text((x+5,y+201),f"Tilt {a[i,7]:.1f} deg   Load BW   H {a[i,3]:.2f}  L {a[i,4]:.2f}  R {a[i,5]:.2f}",fill="white")
                writer.send(np.asarray(canvas))
    finally:writer.close()
    n,secs=imageio_ffmpeg.count_frames_and_secs(str(folder/"entry-pairs.mp4"))
    assert n==len(steps)
    print("Verified",n,secs,flush=True)

if __name__=="__main__":main()
