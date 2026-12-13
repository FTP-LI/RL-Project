"""Paired pre-intervention peaks, one row per inconsistent world."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from audit_roll_landing_196 import OUT
import csv
with (OUT/"before.csv").open() as f:items=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
mpl.font_manager.fontManager.addfont(str(FONT))
mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
fig,axes=plt.subplots(1,2,figsize=(10,5.0),layout="constrained")
for ax,arm,lab in zip(axes,("original","candidate"),("原控制","右踝限幅")):
    data=[]
    for x in items:
        if x["group"]!=arm:continue
        a,b=map(float,(x["peak_a"],x["peak_b"]))
        yes,no=(a,b) if x["ready_a"]=="1" else (b,a)
        assert yes>=330>no
        data.append((no,yes,int(x["world"])))
    data.sort()
    for i,(lo,hi,w) in enumerate(data):
        ax.plot([lo,hi],[i,i],lw=1,c="#adbfc8",zorder=1)
        ax.plot(lo,i,"x",ms=5,color="#b14828",label="未准入" if i==0 else None)
        ax.plot(hi,i,"o",ms=4,mfc="white",mec="#17678a",label="获准入" if i==0 else None)
    ax.axvline(330,ls="--",lw=1.3,color="#1a2f41",label="330°")
    ax.set_yticks([]);ax.set_xlim(295,370);ax.set_xticks([300,310,320,330,340,350,360,370])
    ax.set_xlabel("第601至659步有效转角峰值（°）")
    ax.set_title(f"{lab}中两遍结果不同的{len(data)}例")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),frameon=False,ncols=3)
    ax.spines[["top","left","right"]].set_visible(False)
    print(lab,np.min([x[0] for x in data]),np.max([x[1] for x in data]))
fig.canvas.draw()
ren=fig.canvas.get_renderer()
for text in fig.findobj(mpl.text.Text):
    if text.get_visible() and text.get_text():
        b=text.get_window_extent(ren)
        assert b.x0>=-1 and b.y0>=-1 and b.x1<=fig.bbox.width+1 and b.y1<=fig.bbox.height+1
fig.savefig(OUT/"before.png",dpi=134)
