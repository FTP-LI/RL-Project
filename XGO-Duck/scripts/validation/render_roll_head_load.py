"""Replay measured poses only. One panel per repetition, no mixing archived solver records."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-head-load"
def rows(n):
    with (out/n).open(encoding="utf8") as f:return list(csv.DictReader(f))
def main():
    groups=[("original-a","原控制甲"),("original-b","原控制乙"),("candidate-a","头部俯仰甲"),("candidate-b","头部俯仰乙")]
    ankle=out.parent/"roll-ankle-support"
    source=ROOT/"records/evaluations"
    s={};poses={}
    for w,stage in [(649,out),(236,ankle)]:
        for name,_ in groups:
            folder=source/stage.name
            if stage==ankle and name.startswith("original"):folder=source/"roll-boundary-77"
            with np.load(folder/name/"selected-first/entry/window.npz") as t:
                poses[name+"_"+str(w)]=t["qpos"][:,w]
                for k in range(621,651):
                    i=k-601
                    s[name,w,k]=dict(arm=name,world=w,k=k,ground=int(t["ground_contact"][i,w]),angle=t["angle"][i,w],weighted=t["weighted"][i,w],head=int(t["head_contact"][i,w]),left=int(t["foot_contact"][i,w,0]),right=int(t["foot_contact"][i,w,1]))
    np.savez_compressed(out/"examples.npz",**poses)
    with (out/"examples.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=next(iter(s.values())),lineterminator="\n")
        writer.writeheader();writer.writerows(s.values())
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,1,figsize=(10.2,8.7),layout="constrained")
    for i,(arm,title) in enumerate(groups):
        data=[z for z in rows("detail.csv") if z['arm']==arm]
        v=np.array([float(z['weak_ms']) for z in data])
        axs[0].plot(np.arange(0,36),np.histogram(v,bins=np.arange(-.5,36.5))[0],label=title)
        for j,w in enumerate([649,236]):
            k=list(range(624,649))
            axs[j+1].step(k,[s[arm,w,x]["angle"]-s[arm,w,x]["weighted"] for x in k],where='post',label=title.replace("头部俯仰","双踝") if w==236 else title)
    axs[0].set(title="第624至631步头部弱载时长",xlabel="弱载时长（ms）",ylabel="场景数")
    for ax,title in zip(axs[1:],["649号头部俯仰对照","236号双踝对照"]):
        ax.set(title=title,xlabel="控制步",ylabel="几何与有效转角差（°）")
    for ax in axs:
        ax.grid(alpha=.2);ax.legend(loc="upper left",ncol=2)
    fig.savefig(out/"examples.png",dpi=150);plt.close(fig)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-10
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)

    video=out/"examples.mp4";fps=15
    steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for w,begin,end,keys in [(236,621,651,(639,640,642,643)),(649,621,651,(624,627,629,631))]:
                u,b,c,e=poses["original-a_"+str(w)][0,3:7]
                camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                for k in range(begin,end):
                    im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                    for j,(arm,title) in enumerate(groups):
                        if w==236:title=title.replace("头部俯仰","双踝")
                        x=448*(j%2);y=344*(j//2)
                        a=s[arm,w,k];pos=poses[arm+"_"+str(w)][k-601]
                        p.text((x+12,y+6),f"{w}号  ·  {title}  ·  第{k}步",font=font,fill="white")
                        d.qpos[:]=pos;mujoco.mj_forward(model,d)
                        camera.lookat[:]=(pos[0],pos[1],.117);viewer.update_scene(d,camera=camera)
                        im.paste(Image.fromarray(viewer.render()),(x,y+35))
                        contact="、".join(label for field,label in [("head","头部"),("left","左脚"),("right","右脚")] if int(a[field])) or ("其他部位" if int(a["ground"]) else "未接地")
                        p.text((x+12,y+285),f"拍末接触   {contact}",font=small,fill="#81e4d2" if int(a["ground"]) else "#ffc277")
                        line=f"几何转角 {float(a['angle']):.2f}°      有效转角 {float(a['weighted']):.2f}°"
                        if w==196:line=f"左脚 {float(a['left_bw']):.2f}倍体重    右脚 {float(a['right_bw']):.2f}倍体重    头高 {float(a['height_mm']):.1f}mm"
                        p.text((x+12,y+311),line,font=small,fill="#eee9dd")
                    for _ in range(11 if k in keys else 4):
                        enc.send(im.tobytes());steps.append([w,k])
                    if (w,k) in [(649,629),(236,642)]:im.save(out/f"step-{k}.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups={str(w):[title.replace("头部俯仰","双踝") if w==236 else title for arm,title in groups] for w in [236,649]},steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/"examples.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
