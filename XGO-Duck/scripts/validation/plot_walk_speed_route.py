"""Compare pre-command attrition by group with the required quota."""
from pathlib import Path
import sys
import csv
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,OUT,FONT,FontProperties,np

def chart(stage):
    d=OUT.parent/stage
    def rows(file):
        with (d/file).open(encoding="utf8") as f:return list(csv.DictReader(f))
    obs=rows("admission.csv")
    roles=list(dict.fromkeys(x["role"] for x in obs if x["source"]=="trial"))
    assert roles
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    labels=["站立","前进","后退","左转","右转","左平移","右平移"]
    names=["stand","forward","backward","turn-left","turn-right","strafe-left","strafe-right"]
    fig,axes=plt.subplots(1,len(roles),figsize=(5.05*len(roles),4.1),layout="constrained",squeeze=False)
    y=np.arange(7)
    limit=max(9,max(128-int(r["admitted"]) for r in obs)+2)
    for col,role in enumerate(roles):
        ax=axes[0,col]
        def counts(src,k):return np.array([int(next(v for v in obs if v["role"]==role and v["source"]==src and v["command"]==name)[k]) for name in names])
        before,after=(counts("trial",k) for k in ("before_roll","after_roll"))
        ax.barh(y,before,height=.52,color="#b24b22",label="未进滚翻")
        ax.barh(y,after,left=before,height=.52,color="#276586",label="滚翻后未获准入")
        if len(roles)==2:
            ax.plot(128-counts("original","admitted"),y,'D',mfc="white",mec="#172c43",ms=5,label="原路线合计")
        ax.axvline(6,c="#3c4850",lw=1.1,ls="--")
        for i,n in enumerate(before+after):
            ax.text(n+.28,i,str(n),ha="left",va="center",color="#77230b" if n>6 else "#1c3348")
        ax.set(yticks=y,yticklabels=labels,xticks=range(0,limit,2),xlim=(-.4,limit))
        ax.set_ylim(6.6,-.5)
        ax.set_xlabel("每组128例中未进入末段的数量（例）")
        ax.set_title(["首遍","复遍"][col] if len(roles)==2 else role)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncols=3,fontsize=8,frameon=False)
    fig.savefig(d/"admission.png",dpi=130)
    plt.close(fig)
def landing():
    d=OUT.parent/"walk-speed-route"
    apply_figure_style(sizes=(11,10,9))
    mpl.font_manager.fontManager.addfont(str(FONT))
    mpl.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False})
    fig,(a,b)=plt.subplots(2,1,figsize=(9.2,5.4),gridspec_kw={"height_ratios":[1.65,1]},layout="constrained")
    a.axhline(330,color="#4c5561",lw=1.05,ls="--",label="计入门槛330°")
    for j,key in enumerate(("original","trial")):
        with (d/("775-"+key+".csv")).open(encoding="utf8") as f:obs=list(csv.DictReader(f))
        data={k:np.array([float(r[k]) for r in obs]) for k in obs[0] if k!="source"}
        x=data["control"]
        color=["#215e89","#b44725"][j];label=["原路线","本轮路线"][j]
        y=data["weighted_deg"]
        k=np.argmax(y)
        a.plot(x,y,c=color,lw=1.7,label=label+"计入角度")
        a.plot(x[k],y[k],"o",color=color,ms=5)
        a.annotate(f"{y[k]:.3f}°",(x[k],y[k]),xytext=(6,3 if not j else -13),textcoords="offset points",color=color,fontsize=10)
        b.bar(x+(.20 if j else -.20),data["lost_air"],width=.39,color=color,label=label)
    a.set_xlim(642,664);a.set_ylim(279,362)
    a.set_xticks(range(642,665,2));a.set_ylabel("计入角度（°）")
    b.set_xlim(622,648);b.set_xticks(range(622,649,2));b.set_ylim(0,10.5)
    b.set_ylabel("腾空未计入角度（°）")
    for ax in (a,b):
        ax.set_xlabel("控制步")
        ax.grid(axis="y",color="#dae1e6",lw=.55)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left",ncols=3,fontsize=9,frameon=False)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(d/"landing-775.png",dpi=135)
    plt.close(fig)
if __name__=="__main__":
    name=sys.argv[1] if len(sys.argv)>1 else "walk-speed-route"
    if name=="walk-speed-route":landing()
    chart(name)
