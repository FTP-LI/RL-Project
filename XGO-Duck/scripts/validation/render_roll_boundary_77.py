"""Replay measured poses only. One panel per repetition, no mixing archived solver records."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-boundary-77"
def rows(n):
    with (out/n).open(encoding="utf8") as f:return list(csv.DictReader(f))
def main():
    s={(z['arm'],int(z['world']),int(z['k'])):z for z in rows("controls.csv")}
    groups=[("original-a","原控制甲"),("original-b","原控制乙"),("candidate-a","扩展排序甲"),("candidate-b","扩展排序乙")]
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,1,figsize=(10.2,8.7),layout="constrained")
    for name,tag,col in [('probe.csv','sorted','#398478'),('boundary.csv','original','#396795'),('boundary.csv','candidate','#c96629')]:
        v=[z for z in rows(name) if z['group']==tag and z['event'].startswith('post')]
        axs[0].plot([int(z['ms']) for z in v],[max(1e-10,float(z['omega'])) for z in v],color=col,label={'original':'原控制','sorted':'只排积分','candidate':'扩展排序'}[tag])
    axs[0].set(yscale="log",xlabel="快照后时间（ms）",ylabel="最大轴差（rad/s）",title="77号两遍躯干角速度差异")
    axs[0].set_yticks([1e-10,1e-8,1e-6,1e-4,1e-2],['0','1e−8','1e−6','1e−4','1e−2'])
    axs[0].axvline(20,ls=":",color="#555555")
    axs[0].legend(ncol=3,loc="upper left")
    for i,(arm,title) in enumerate(groups):
        kk=list(range(624,647))
        seq=[s[arm,77,k] for k in kk]
        axs[1].step(kk,[float(z['angle'])-float(z['weighted']) for z in seq],where="post",label=title)
        kk=list(range(667,681))
        seq=[s[arm,196,k] for k in kk]
        axs[2].plot(kk,[float(z['left_bw'])+float(z['right_bw']) for z in seq],label=title)
    axs[1].set(ylabel="累计差值（°）",title="77号几何转角与有效转角之差",xlabel="控制步")
    axs[1].legend(ncol=4,loc="upper left")
    axs[2].set(ylabel="双脚载荷（倍体重）",title="196号双脚每拍平均载荷",xlabel="控制步")
    for ax in axs:ax.grid(alpha=.2)
    fig.savefig(out/"boundary.png",dpi=160);plt.close(fig)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-10
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    poses=dict(np.load(out/"poses.npz"))
    video=out/"boundary.mp4";fps=15
    steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for w,begin,end,keys in [(77,620,651,(627,631,642,644)),(196,662,685,(667,674,677)),(775,624,649,(629,636,643))]:
                u,b,c,e=poses["original-a_"+str(w)][0,3:7]
                camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                for k in range(begin,end):
                    im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                    for j,(arm,title) in enumerate(groups):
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
                    if w==77 and k==642:im.save(out/"step-642.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/"poses.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
