"""Measured 20 ms playback. Never draw synthetic poses or interpolate across the old interruption."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-landing-196"
def rows(n):
    with (out/n).open(encoding="utf8") as f:return list(csv.DictReader(f))
def curves(s,archive):
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,axs=plt.subplots(3,2,figsize=(12.4,8.6),layout="constrained")
    colors=["#175e90","#ae4c1f","#11745c"]
    for j,groups in enumerate(([("original-a",196,"原控制甲"),("original-b",196,"原控制乙"),("original-a",861,"861号参照")],
                                [("candidate-a",196,"候选甲"),("candidate-b",196,"候选乙"),("history",196,"旧设置补录")])):
        a,b,c=axs[:,j]
        for n,(arm,w,label) in enumerate(groups):
            y=[s[arm,w,k] for k in range(650,701)]
            t=np.arange(650,701)
            opts=dict(label=label,c=colors[n],ls=["-","--",":"][n],lw=1.6)
            a.plot(t,[float(q["left_bw"])-float(q["right_bw"]) for q in y],**opts)
            b.plot(t,[float(q["pitch_rate"]) for q in y],**opts)
            c.plot(t,[float(q["head_mm"]) for q in y],**opts)
        a.set_title(["原控制与同组参照","右踝限幅与旧设置补录"][j],fontsize=12)
        a.axhline(0,c="#565c62",lw=.65)
        a.legend(fontsize=8,ncols=3,frameon=False,loc="upper right")
        b.axhline(0,c="#565c62",lw=.65)
        for ax,key in [(b,"pitch_rate"),(c,"head_mm")]:
            ax.plot(range(650,671),[float(archive[k][key]) for k in range(650,671)],color="#292735",lw=1.35,marker=".",ms=4,label="上次中断轨迹")
            ax.scatter([700],[float(archive[700][key])],marker="x",s=42,c="#292735",label="第700步保护帧")
            ax.legend(fontsize=8,ncols=2,frameon=False,loc="lower left")
        for ax in (a,b,c):
            ax.axvspan(659.5,662.5,color="#ede0c4",alpha=.53,zorder=-10)
            ax.axvline(667,c="#62556f",ls=":",lw=.9)
            ax.set_xticks([650,655,660,667,675,680,685,690,695,700])
            ax.set_xlim(649,701)
            ax.grid(axis="y",lw=.5,color="#cfd6dc")
            ax.spines[["top","right"]].set_visible(False)
        c.set_xlabel("控制步")
    for axes in axs:
        lo=min(axis.get_ylim()[0] for axis in axes);hi=max(axis.get_ylim()[1] for axis in axes)
        for axis in axes:axis.set_ylim(lo,hi+(hi-lo)*.15)
    axs[0,0].set_ylabel("左减右的载荷差/整机重量")
    axs[1,0].set_ylabel("俯仰角速度（rad/s）")
    axs[2,0].set_ylabel("头部参考点高度（mm）")
    for pair in axs:
        for axis in pair:
            lo,hi=axis.get_ylim();axis.set_yticks([v for v in axis.get_yticks() if lo<=v<=hi])
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            box=text.get_window_extent(ren)
            assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,text.get_text()
    fig.savefig(out/"landing.png",dpi=134)
    for i,ax in enumerate(axs.flat):
        fig.savefig(ROOT/f"records/experiments/roll-landing-196/axis-{i}.png",dpi=94,bbox_inches=ax.get_tightbbox(ren).transformed(fig.dpi_scale_trans.inverted()).padded(.03))
    plt.close(fig)
def main():
    s={(x["arm"],int(x["world"]),int(x["k"])):x for x in rows("series.csv")}
    old={int(x["k"]):x for x in rows("archived.csv") if x["arm"]=="candidate-b"}
    curves(s,old)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.48;camera.elevation=-12
    font=ImageFont.truetype(str(FONT),17);small=ImageFont.truetype(str(FONT),15)
    poses=dict(np.load(out/"poses.npz"));history=dict(np.load(out/"archived-poses.npz"))
    video=out/"landing.mp4";fps=15
    groups=[("original-a",196,"原控制甲"),("original-b",196,"原控制乙"),("original-a",861,"同组成功参照"),
            ("stop",196,"上次中断记录"),("candidate-a",196,"右踝限幅甲"),("candidate-b",196,"右踝限幅乙")]
    steps=sum(([k]*(6 if 658<=k<=672 else 3) for k in range(650,701)),[])+[700]*15
    enc=imageio_ffmpeg.write_frames(str(video),(1152,624),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=384,height=208) as viewer:
            for k in range(650,701):
                im=Image.new("RGB",(1152,624),"#102331");p=ImageDraw.Draw(im)
                for j,(arm,w,title) in enumerate(groups):
                    x=384*(j%3);y=312*(j//3)
                    p.text((x+12,y+5),f"{w}号 · {title} · 第{k}步",font=font,fill="white")
                    if arm=="stop" and k not in old:
                        p.text((x+40,y+131),"第671至699步无原始记录",font=font,fill="#ffcf84")
                        continue
                    if arm=="stop":
                        a=old[k];pos=history["stop"] if k==700 else history["candidate-b"][k-601]
                        load="上次此帧未存分脚载荷" if k!=700 else "保护触发 · 头部穿入6.925mm"
                        if k==650:load="第650步原始分脚载荷见报告"
                    else:
                        a=s[arm,w,k];pos=poses[arm+"_"+str(w)][k-601]
                        load=f"左脚 {float(a['left_bw']):.2f}    右脚 {float(a['right_bw']):.2f}    （整机重量倍数）"
                    yaw=poses["original-a_"+str(w)][0,3:7];u,b,c,e=yaw
                    camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                    d.qpos[:]=pos;mujoco.mj_forward(model,d)
                    camera.lookat[:]=(pos[0],pos[1],.122);viewer.update_scene(d,camera=camera)
                    im.paste(Image.fromarray(viewer.render()),(x,y+34))
                    p.text((x+10,y+248),load,font=small,fill="#80ded1")
                    p.text((x+10,y+274),f"角速度 {float(a['omega']):.2f}rad/s     头高 {float(a['head_mm']):.1f}mm",font=small,fill="#ffce80")
                for _ in range(steps.count(k)):enc.send(im.tobytes())
                if k in (667,700):im.save(out/f"step-{k}.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),pose_hashes={n:digest(out/n) for n in ("poses.npz","archived-poses.npz")}))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
