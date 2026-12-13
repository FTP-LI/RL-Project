"""Render recorded poses and align actual landing increments to the 20 ms scoring clock."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-contact-775"
def rows(file):
    with (out/file).open(encoding="utf-8") as f:return list(csv.DictReader(f))
def main():
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    ref=read(out/"decision.json")["reference"]
    series=[("original-a",ref),("original-a",775),("original-b",775),("candidate-a",775),("candidate-b",775)]
    labels=[f"{ref}号原控制甲","775号原控制甲","775号原控制乙","775号候选甲","775号候选乙"]
    ev=rows("events.csv")
    samples=rows("loads.csv")
    fig,(ax,ay)=plt.subplots(2,1,figsize=(10.5,6.45),layout="constrained",height_ratios=[1.42,1])
    pal=["#146846","#235b8a","#5382ac","#aa4226","#d28637"]
    for i,(arm,w) in enumerate(series):
        data=[v for v in ev if v["arm"]==arm and int(v["world"])==w and 624<=int(v["k"])<=646]
        assert len(data)==23
        xs=np.array([int(row["k"]) for row in data])
        ys=[float(row["lost"]) for row in data]
        for x,v in zip(xs,ys):
            if v>.05:
                ax.bar(x,1,bottom=3.5-i,width=.95,color=pal[i])
                ax.text(x,4-i,f"{v:.1f}",ha="center",va="center",color="white" if i!=4 else "#17252b",fontsize=8)
        if w==ref:continue
        trace=[v for v in samples if v["arm"]==arm and int(v["world"])==w and 467<=int(v["ms"])<=496]
        ay.plot([int(v["ms"])-481 for v in trace],[float(v["ground"]) for v in trace],lw=1.25,c=pal[i],label=labels[i],ls="--" if i%2==0 else "-",marker=["","o","x","s","^"][i],ms=4,markerfacecolor="white")
    ax.set(yticks=list(range(4,-1,-1)),yticklabels=labels,xlim=(623.45,646.55),ylim=(-.55,4.55),xticks=range(624,647,2),xlabel="控制步")
    ax.set_title("未接地时扣除的前向转角（°）",fontsize=12)
    ax.set_xticks(np.arange(624.5,646,1),minor=True)
    ax.grid(axis="x",which="minor",color="#e4e9ee",lw=.5)
    ax.tick_params(axis="x",which="minor",length=0)
    ay.axvline(0,ls=":",lw=1.3,color="#353e4a")
    ay.legend(ncols=4,frameon=False,fontsize=8,loc="upper center")
    ay.set_xlabel("相对第624步末的求解起始时间（ms）")
    ay.set_ylabel("法向力/整机重量")
    ay.set_ylim(0,ay.get_ylim()[1]*1.3)
    ay.grid(axis="y",color="#e4e9ee",lw=.55)
    for a in (ax,ay):a.spines[["top","right"]].set_visible(False)
    for axis in (ax,ay):
        for get,setvals,bounds in ((axis.get_xticks,axis.set_xticks,axis.get_xlim()),(axis.get_yticks,axis.set_yticks,axis.get_ylim())):
            setvals([v for v in get() if bounds[0]<=v<=bounds[1]])
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in fig.findobj(mpl.text.Text):
        if artist.get_visible() and artist.get_text():
            box=artist.get_window_extent(renderer)
            assert box.x0>=-1 and box.y0>=-1 and box.x1<=fig.bbox.width+1 and box.y1<=fig.bbox.height+1,(artist.get_text(),box,fig.bbox)
    fig.savefig(out/"contact.png",dpi=135)
    for panel,name in ((ax,"miss"),(ay,"timing")):
        fig.savefig(ROOT/"records/experiments/roll-contact-775"/(name+".png"),dpi=110,bbox_inches=panel.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).padded(.04))
    plt.close(fig)
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-11
    font=ImageFont.truetype(str(FONT),17);small=ImageFont.truetype(str(FONT),15)
    poses=dict(np.load(out/"poses.npz"))
    video=out/"slow-motion.mp4"
    fps=15
    steps=sum(([k]*(5 if 623<=k<=647 else 2) for k in range(601,671)),[])
    encoder=imageio_ffmpeg.write_frames(str(video),(1152,592),fps=fps,codec="libx264",quality=8);encoder.send(None)
    try:
        with mujoco.Renderer(model,width=384,height=208) as viewer:
            for k in range(601,671):
                canvas=Image.new("RGB",(1152,592),"#102331");draw=ImageDraw.Draw(canvas)
                draw.text((22,43),f"滚翻第{k}步",font=ImageFont.truetype(str(FONT),28),fill="#f4fbff")
                draw.text((22,98),f"第600步后{(k-600)*20}ms",font=font,fill="#80dac9")
                for j,label in enumerate(["上排看两遍原控制","下排从左到右为参照、候选甲和候选乙","底部数值为这一拍未计入的角度"]):
                    draw.text((22,154+30*j),label,font=font,fill="white")
                for index in (1,2,0,3,4):
                    cell={1:1,2:2,0:3,3:4,4:5}[index]
                    x=384*(cell%3);y=296*(cell//3)
                    arm,w=series[index];q=poses[arm+"_"+str(w)]
                    pos=q[k-601];a,b,c,e=q[0,3:7]
                    camera.azimuth=90+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
                    d.qpos[:]=pos;mujoco.mj_forward(model,d)
                    camera.lookat[:]=(pos[0],pos[1],.105);viewer.update_scene(d,camera=camera)
                    canvas.paste(Image.fromarray(viewer.render()),(x,y+36))
                    draw.text((x+12,y+6),labels[index],font=font,fill="white")
                    row=next((v for v in ev if v["arm"]==arm and int(v["world"])==w and int(v["k"])==k),None)
                    if row:
                        on=int(row["ground"])
                        message=("接地" if on else "未接地")+f"   {max(0,float(row['lost'])):.2f}°   前20ms受力{row['load_ms']}次"
                        draw.text((x+12,y+255),message,font=small,fill="#92ebdc" if on else "#ffbc71")
                for _ in range(steps.count(k)):encoder.send(canvas.tobytes())
                if k==624:canvas.save(out/"frame-624.png")
    finally:encoder.close()
    with np.load(out/"guard.npz") as guard:
        q=poses["candidate-b_196"]
        pair=[q[-1],guard["qpos"][0]]
    frame=Image.new("RGB",(768,265),"#102331");draw=ImageDraw.Draw(frame)
    with mujoco.Renderer(model,width=384,height=208) as viewer:
        camera.azimuth=90+np.degrees(np.arctan2(2*(q[0,3]*q[0,6]+q[0,4]*q[0,5]),1-2*(q[0,5]**2+q[0,6]**2)))
        for j,pos in enumerate(pair):
            d.qpos[:]=pos;mujoco.mj_forward(model,d)
            camera.lookat[:]=(pos[0],pos[1],.105);viewer.update_scene(d,camera=camera)
            frame.paste(Image.fromarray(viewer.render()),(j*384,0))
            draw.text((j*384+12,222),["196号候选乙 · 第670步","196号候选乙 · 第700步保护触发"][j],font=font,fill="white")
    frame.save(out/"guard.png")
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(arms=series,control_steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses_sha256=digest(out/"poses.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
