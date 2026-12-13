"""Synchronized playback of the landing intervention, including the prior guard exit."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-stance-amplitude"

def rows(p):
    with p.open(encoding="utf8") as f:return list(csv.DictReader(f))
def main():
    poses=dict(np.load(out/"comparison.npz"))
    records={(z["stage"],z["arm"],int(z["world"]),int(z["k"])):z for z in rows(out/"response.csv")}
    groups=[("roll-hip-amplitude","candidate-a","统一幅度甲"),("roll-hip-amplitude","candidate-b","统一幅度乙"),("roll-stance-amplitude","candidate-a","分时幅度甲"),("roll-stance-amplitude","candidate-b","分时幅度乙")]
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,1,figsize=(10,8.5),layout="constrained")
    for ax,field,title,unit in zip(axs,["hip","pitch","head_mm"],["628号双髋俯仰镜像均值","628号躯干俯仰速度","628号头部高度"],["角度（rad）","转速（rad/s）","头高（mm）"]):
        for label,arm,tag in groups:
            kk=[k for k in range(650,710) if (label,arm,628,k) in records]
            if kk:ax.plot(kk,[float(records[label,arm,628,k][field]) for k in kk],label=tag)
        ax.set(title=title,ylabel=unit,xlabel='控制步')
        ax.axvspan(652,657,color="#999999",alpha=.10)
        ax.grid(alpha=.2)
    axs[0].legend(ncol=2,fontsize=8,loc="lower right")
    fig.savefig(out/"response.png",dpi=145);plt.close(fig)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-11
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    video=out/"landing.mp4";fps=15;steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for w,begin,end,keys in [(628,650,710,(652,658,662,674,709)),(196,650,686,(654,663,677))]:
                u,b,c,e=poses["roll-hip-amplitude_candidate-a_"+str(w)][0,3:7]
                camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                for k in range(begin,end):
                    im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                    for j,(label,arm,title) in enumerate(groups):
                        x=448*(j%2);y=344*(j//2)
                        name=label+"_"+arm+"_"+str(w)
                        p.text((x+12,y+6),f"{w}号  ·  {title}  ·  第{k}步",font=font,fill="white")
                        if name not in poses or k-601>=len(poses[name]):
                            p.text((x+32,y+150),"保护中断，后续无记录",font=font,fill="#ffc277");continue
                        pos=poses[name][k-601]
                        d.qpos[:]=pos;mujoco.mj_forward(model,d)
                        camera.lookat[:]=(pos[0],pos[1],.117);viewer.update_scene(d,camera=camera)
                        im.paste(Image.fromarray(viewer.render()),(x,y+35))
                        a=records[label,arm,w,k]
                        contact="、".join(v for field,v in [("left","左脚"),("right","右脚")] if int(a[field])) or "双脚均离地"
                        p.text((x+12,y+285),f"拍末接触   {contact}",font=small,fill="#81e4d2" if int(a["left"]) or int(a["right"]) else "#ffc277")
                        line=f"髋偏移幅度 {float(a['alpha']):.2f}rad    转速 {float(a['pitch']):+.2f}rad/s" if k<709 or float(a["depth_mm"])<=5 else "第709步触发头部保护"
                        p.text((x+12,y+311),line,font=small,fill="#eee9dd")
                    for _ in range(10 if k in keys else 3):
                        enc.send(im.tobytes());steps.append([w,k])
                    if (w,k) in [(628,658),(628,709)]:im.save(out/f"step-{k}.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/"comparison.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
