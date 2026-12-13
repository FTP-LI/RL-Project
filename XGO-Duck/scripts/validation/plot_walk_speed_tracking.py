"""One-second means, the target, and the time spent below target."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text
from plot_roll_neck_ablation import apply_figure_style,plt
from analyze_walk_speed_tracking import OUT,NAMES,ROLES
FONT=Path("/mnt/c/Windows/Fonts/msyh.ttc")
def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def draw(compare=False):
    apply_figure_style(sizes=(11,10,9))
    cn=FONT.exists()
    if cn:
        mpl.font_manager.fontManager.addfont(str(FONT))
        mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    s=rows("matched-seconds.csv" if compare else "seconds.csv")
    ph=rows("phases.csv")
    fig,axes=plt.subplots(3,2,figsize=(10.8,7.4),gridspec_kw={"width_ratios":[1.7,1]},layout="constrained")
    colors=["#21638a","#c45623","#08795c"]
    titles=["前进","左平移","右平移"] if cn else ["Forward","Left","Right"]
    for i,name in enumerate(NAMES):
        a,b=axes[i];target=.15 if i==0 else .08
        t=np.arange(1,21)
        a.axhline(target,ls="--",color="#424954",lw=1.25,label="指令" if cn else "Target")
        if not compare:a.axvspan(4.5,5.5,color="#ece6d8",alpha=.7)
        ar=["original-a","original-b","forward-014" if i==0 else "lateral-022"] if compare else ROLES
        for j,key in enumerate(ar):
            subset=[r for r in s if r['command']==name and (r["arm"]==key and r["role"]==ROLES[1] if compare else r["role"]==key)]
            assert len(subset)==20
            leg=(["原控制甲","原控制乙","单项对照"] if compare else ["首遍","复遍"])[j] if cn else key
            a.plot(t,[float(r["mean"]) for r in subset],marker=["o","x","s"][j],ms=4.3,
                   ls=["-","--","-"][j],lw=1.35,c=colors[j],label=leg,markerfacecolor="white")
        a.set_xlim(.6,20.4);a.set_xticks([1,4,6,10,15,20]);a.set_ylim(0,.225 if i==0 else .112)
        a.set_ylabel(titles[i]+" (m/s)")
        a.legend(loc="upper center",ncols=4,fontsize=8,frameon=False)
        if i==2:a.set_xlabel("末段指令发出后的秒数" if cn else "Second of command")
        if compare:
            stats=rows("matched.csv")
            for j,k in enumerate(ar):
                vals=[float(next(p["steady_mae"] for p in stats if p['role']==role and p["arm"]==k and p["command"]==name))*1000 for role in ROLES]
                bars=b.bar(np.arange(2)+(j-1)*.25,vals,width=.23,color=colors[j])
                b.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
            b.set_xticks([0,1],["入口一","入口二"] if cn else ["A","B"])
            b.set_ylim(0,b.get_ylim()[1]*1.22)
        else:
            for j,role in enumerate(ROLES):
                rec=next(p for p in ph if p["role"]==role and p["command"]==name)
                vals=np.array([float(rec[key+"_gap_m"]) for key in ("first","s2_4","s5","s6_20")])*100
                bars=b.bar(np.arange(4)+(j-.5)*.36,vals,width=.34,color=colors[j])
                b.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
            b.set_ylim(-10 if i==0 else -1,b.get_ylim()[1]*1.22);b.axhline(0,lw=.7,c=".45")
            b.set_xticks(range(4),["1","2–4","5","6–20"])
            if i==2:b.set_xlabel("秒序号" if cn else "Seconds")
        for ax in (a,b):
            lo,hi=ax.get_ylim();ax.set_yticks([v for v in ax.get_yticks() if lo<=v<=hi])
            ax.grid(axis="y",lw=.5,color="#dae1e6");ax.set_axisbelow(True)
            ax.spines[["right","top"]].set_visible(False)
    axes[0,0].set_title(("入口二的逐秒速度" if compare else "开发路线的逐秒速度") if cn else "Speed along command")
    axes[0,1].set_title(("稳态平均绝对误差（mm/s）" if compare else "分段累计距离缺口（cm）") if cn else ("Steady MAE (mm/s)" if compare else "Distance deficit (cm)"))
    fig.set_dpi(125);fig.canvas.draw()
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    print("Overlaps",[(i,j) for i,b in enumerate(boxes) for j,c in enumerate(boxes[:i]) if b.overlaps(c)])
    fig.savefig(OUT/("comparison.png" if compare else "phases.png"),dpi=125);plt.close(fig)
if __name__=="__main__":
    draw()
    if (OUT/"matched-seconds.csv").exists():draw(True)
