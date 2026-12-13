"""Synchronized playback of the landing intervention, including the prior guard exit."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-stance-event"
before=out.parent/"roll-angle-reserve"
def rows(p):
    with p.open(encoding="utf8") as f:return list(csv.DictReader(f))
def main():
    poses={};records={}
    for label,directory in [("old",before),("new",out)]:
        poses[label]=dict(np.load(directory/"poses.npz"))
        for z in rows(directory/"controls.csv"):records[label,z["arm"],int(z["world"]),int(z['k'])]=z
    for z in rows(before/"summary.csv"):
        if z["arm"]=="candidate-a":assert z['ready']==""
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,1,figsize=(10,8.5),layout="constrained")
    groups=[("new","original-a","原控制甲"),("new","original-b","原控制乙"),("old","candidate-a","固定时刻"),("new","candidate-a","按接地触发甲")]
    for i,(w,field,name,unit) in enumerate([(196,"pitch","196号躯干俯仰速度","角速度（rad/s）"),(206,"weighted","206号有效转角","转角（°）"),(236,"weighted","236号有效转角","转角（°）")]):
        ax=axs[i];kk=list(range(648,681))
        for label,arm,title in groups+[("new","candidate-b","按接地触发乙")]:
            if (label,arm,w,680) not in records:continue
            ax.plot(kk,[float(records[label,arm,w,k][field]) for k in kk],label=title)
        if i:ax.axhline(330,ls=':',color='#445566')
        ax.set(title=name,ylabel=unit,xlabel="控制步")
        ax.grid(alpha=.16)
    axs[0].legend(ncol=3,loc='upper right',fontsize=8)
    fig.savefig(out/"landing.png",dpi=145);plt.close(fig)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-11
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    video=out/"landing.mp4";fps=15;steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for w,begin,end,keys in [(206,625,659,(629,630,654)),(236,636,659,(642,644,654)),(196,649,709,(650,654,663,677,685,708))]:
                u,b,c,e=poses["old"]["original-a_"+str(w)][0,3:7]
                camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                for k in range(begin,end):
                    im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                    for j,(label,arm,title) in enumerate(groups):
                        x=448*(j%2);y=344*(j//2)
                        name=arm+"_"+str(w)
                        p.text((x+12,y+6),f"{w}号  ·  {title}  ·  第{k}步",font=font,fill="white")
                        if name not in poses[label] or k-601>=len(poses[label][name]):
                            p.text((x+32,y+150),"保护中断，后续无记录",font=font,fill="#ffc277");continue
                        pos=poses[label][name][k-601]
                        d.qpos[:]=pos;mujoco.mj_forward(model,d)
                        camera.lookat[:]=(pos[0],pos[1],.117);viewer.update_scene(d,camera=camera)
                        im.paste(Image.fromarray(viewer.render()),(x,y+35))
                        if k>700:
                            limit="第708步触发头部保护" if label=='old' and k==708 else "落地阶段"
                            p.text((x+14,y+291),limit,font=font,fill="#ffc277");continue
                        a=records[label,arm,w,k]
                        contact="、".join(v for field,v in [("head","头部"),("left","左脚"),("right","右脚")] if int(a[field])) or ("其他部位" if int(a["ground"]) else "未接地")
                        p.text((x+12,y+285),f"拍末接触   {contact}",font=small,fill="#81e4d2" if int(a["ground"]) else "#ffc277")
                        line=f"转速 {float(a['pitch']):+.2f}rad/s      有效转角 {float(a['weighted']):.2f}°"
                        p.text((x+12,y+311),line,font=small,fill="#eee9dd")
                    for _ in range(10 if k in keys else 3):
                        enc.send(im.tobytes());steps.append([w,k])
                    if (w,k) in [(236,642),(196,677),(196,708)]:im.save(out/f"step-{k}.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=[digest(p/"poses.npz") for p in [before,out]]))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
