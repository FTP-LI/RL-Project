"""Replay measured poses only. One panel per repetition, no mixing archived solver records."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-solver-77"
def rows(n):
    with (out/n).open(encoding="utf8") as f:return list(csv.DictReader(f))
def draw(series):
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,1,figsize=(10.2,8.7),layout="constrained",height_ratios=[1.15,1,1])
    a,b,c=axs
    palette=["#15578b","#ba4d1c"]
    pairs=rows("differences.csv")
    for i,(key,label) in enumerate([("original","原控制"),("candidate","接触行排序")]):
        y=np.array([float(v["max_omega"]) for v in pairs if v["group"]==key][:20])
        a.plot(np.arange(1,21),y,marker=["o","s"][i],ms=4,label=label,lw=1.6,color=palette[i],ls=["-","--"][i])
    a.set_yscale("symlog",linthresh=1.e-9)
    a.set(xlim=(.6,20.4),xticks=range(1,21),xlabel="第601步内的求解时刻（ms）",ylabel="最大轴差（rad/s）")
    a.set_title("躯干角速度差",loc="left")
    a.legend(frameon=False,loc="upper left",ncols=2)
    data=rows("solver.csv")
    for i,t in enumerate("ab"):
        y=[float(v["head"]) for v in data if v["arm"]=="original-"+t and 526<=int(v["ms"])<=567]
        b.plot(np.arange(526,568),y,marker=["o","s"][i],ms=3,color=palette[i],label=["原控制甲","原控制乙"][i],lw=1.3,ls=["-","--"][i])
    for x in [541,561]:b.axvline(x,color="#433865",lw=1,ls=":")
    b.set(xlabel="求解结束时刻（ms）",ylabel="头部载荷/整机重量",xticks=[526,531,536,541,546,551,556,561,566],xlim=(525,568))
    b.set_ylim(-.06,b.get_ylim()[1]*1.24)
    b.set_title("头部卸载与拍末采样",loc="left");b.legend(loc="upper right",frameon=False,ncols=2)
    for i,key in enumerate(["original","candidate"]):
        ticks=list(range(624,647))
        for j,t in enumerate("ab"):
            xy=[series[key+"-"+t,k] for k in ticks]
            y=[float(v["angle"])-float(v["weighted"]) for v in xy]
            c.plot(ticks,y,label=["原控制","排序"][i]+["甲","乙"][j],lw=1.5,c=palette[i],ls=["-","--"][j])
            c.scatter([x for x,v in zip(ticks,xy) if v["ground"]=="0"],[h for h,v in zip(y,xy) if v["ground"]=="0"],marker=["o","s"][j],s=26,color=palette[i])
    c.set(xlim=(623.5,646.5),xticks=ticks,xlabel="控制步（标记表示拍末未接地）",ylabel="累计未计入角度（°）")
    c.set_ylim(min(0,c.get_ylim()[0]),c.get_ylim()[1]*1.27)
    c.set_title("几何转角与有效转角之差",loc="left")
    c.legend(frameon=False,ncols=4,loc="upper left")
    for ax in axs:
        ax.tick_params(labelsize=9);ax.grid(axis="y",lw=.5,color="#cfd6dc")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"solver.png",dpi=134)
    plt.close(fig)
def main():
    s={(x["arm"],int(x["k"])):x for x in rows("controls.csv")}
    draw(s)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-10
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    poses=dict(np.load(out/"poses.npz"))
    video=out/"solver.mp4";fps=15
    groups=[("original-a","原控制甲"),("original-b","原控制乙"),("candidate-a","接触行排序甲"),("candidate-b","接触行排序乙")]
    steps=sum(([k]*(10 if k in (627,628,642) else 6 if 624<=k<=646 else 2) for k in range(612,660)),[])+[659]*15
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    yaw=poses["original-a"][0,3:7];u,b,c,e=yaw
    camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for k in range(612,660):
                im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                for j,(arm,title) in enumerate(groups):
                    x=448*(j%2);y=344*(j//2)
                    a=s[arm,k];pos=poses[arm][k-601]
                    p.text((x+12,y+6),f"77号  ·  {title}  ·  第{k}步",font=font,fill="white")
                    d.qpos[:]=pos;mujoco.mj_forward(model,d)
                    camera.lookat[:]=(pos[0],pos[1],.117);viewer.update_scene(d,camera=camera)
                    im.paste(Image.fromarray(viewer.render()),(x,y+35))
                    contact="、".join(label for field,label in [("head","头部"),("left","左脚"),("right","右脚")] if int(a[field])) or ("其他部位" if int(a["ground"]) else "未接地")
                    p.text((x+12,y+285),f"拍末接触   {contact}",font=small,fill="#81e4d2" if int(a["ground"]) else "#ffc277")
                    p.text((x+12,y+311),f"几何转角 {float(a['angle']):.2f}°      有效转角 {float(a['weighted']):.2f}°",font=small,fill="#eee9dd")
                for _ in range(steps.count(k)):enc.send(im.tobytes())
                if k in (627,628,642):im.save(out/f"step-{k}.png")
            incident=Image.new("RGB",(1344,628),"#102331");p=ImageDraw.Draw(incident)
            for j,k in enumerate((667,674,697)):
                for row,arm in enumerate(("candidate-a","candidate-b")):
                    x=448*j;y=314*row;pos=poses[arm+"_196"][k-601]
                    u,b,c,e=poses[arm+"_196"][0,3:7]
                    camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                    d.qpos[:]=pos;mujoco.mj_forward(model,d)
                    camera.lookat[:]=(pos[0],pos[1],.12);viewer.update_scene(d,camera=camera)
                    incident.paste(Image.fromarray(viewer.render()),(x,y+34))
                    a=next(z for z in rows("guard-196.csv") if z['arm']==arm and int(z["k"])==k)
                    p.text((x+14,y+5),f"196号  ·  排序{'甲乙'[row]}  ·  第{k}步",font=font,fill="white")
                    p.text((x+14,y+283),f"头高 {float(a['height_mm']):.1f}mm    左脚 {a['left']}    右脚 {a['right']}    角速度 {float(a['omega']):.2f}rad/s",font=small,fill="#80ded1" if row==0 else "#ffce80")
            incident.save(out/"guard-196.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/"poses.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
