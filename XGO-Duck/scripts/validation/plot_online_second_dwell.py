"""Compare the saved fork with two independent live continuations."""
from review_online_second_dwell import rows as read_table,OUT,FOCUS
from render_getup_early_blend import apply_figure_style,plt
LABELS=["Saved comparison","Live A","Live B"]

def plot():
    roles=["second-dwell","selected-first","selected-repeat"]
    rows=[dict(r,world=int(r["world"]),control=int(r["control"]),tilt_deg=float(r["tilt_deg"]),speed_rad_s=float(r["speed_rad_s"])) for r in read_table(OUT/"focus-trace.csv")]
    apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,2,figsize=(10,5.8),layout="constrained")
    for i,w in enumerate(FOCUS):
        for j,role in enumerate(roles):
            subset=[r for r in rows if r["world"]==w and r["role"]==role and 175<=r["control"]<=550]
            for ax,key,title,unit in zip(axes[i],("tilt_deg","speed_rad_s"),("Trunk tilt","Trunk angular speed"),("Tilt (deg)","Speed (rad/s)")):
                ax.plot([r["control"] for r in subset],[r[key] for r in subset],
                        color=("#276589","#c3741c","#743477")[j],ls=("-","--","-.")[j],label=LABELS[j])
                ax.set(title=f"World {w} | {title}",ylabel=unit)
                if i==1:ax.set_xlabel("Control step (20 ms)")
        axes[i,0].axhline(15.,color="#616161",lw=.9,ls=":")
        axes[i,1].axhline(1.,color="#616161",lw=.9,ls=":",label="Hold limit")
        for ax in axes[i]:
            ax.axvline(401,color="#777777",ls=":",lw=1.)
            ax.set_ylim(bottom=0)
            ax.set_xlim(175,550)
    axes[0,0].set_ylim(top=max(.2,axes[0,0].get_ylim()[1]*1.35))
    axes[0,0].legend(loc="upper center",ncol=3,fontsize=8)
    # Only visible ticks are drawn. Locators also create labels outside the view limits.
    for ax in axes.flat:
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=axis.get_view_interval()
            axis.set_ticks([t for t in axis.get_ticklocs() if lo<=t<=hi])
    fig.set_dpi(145)
    fig.canvas.draw()
    from matplotlib.text import Text
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(OUT/"focus.png",dpi=145)
    plt.close(fig)

def tracking():
    series={}
    for key,label in (("selected-first","Live A"),("selected-repeat","Live B")):
        path=OUT/(key+"-axis.csv")
        if path.exists():series[label]=read_table(path)
    if not series:return
    fig,axes=plt.subplots(3,2,figsize=(10,7.6),layout="constrained")
    for i,(cmd,title) in enumerate([("forward","Forward"),("backward","Backward"),("turn-left","Turn left"),("turn-right","Turn right"),("strafe-left","Strafe left"),("strafe-right","Strafe right")]):
        ax=axes.flat[i]
        for j,(label,data) in enumerate(series.items()):
            sub=[x for x in data if x["command"]==cmd]
            assert len(sub)==20
            if not j:ax.axhline(float(sub[0]["target"]),color="#494d58",lw=1.5,ls=":",label="Target")
            ax.plot([int(x["second"]) for x in sub],[float(x["speed"]) for x in sub],color=("#276589","#b64b23")[j],label=label,ls=("-","--")[j],marker=("o","s")[j],ms=3)
        ax.set(title=title,xlim=(.5,20.5),xticks=[1,5,10,15,20],ylabel="Rate (rad/s)" if i in (2,3) else "Speed (m/s)")
        ax.set_ylim(0,max(ax.get_ylim()[1],float(sub[0]["target"]))*1.45)
        if i>=4:ax.set_xlabel("Time after command (s)")
    axes[0,0].legend(loc="upper center",ncol=3,fontsize=8)
    # Only visible ticks are drawn. Locators also create labels outside the view limits.
    for ax in axes.flat:
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=axis.get_view_interval()
            axis.set_ticks([t for t in axis.get_ticklocs() if lo<=t<=hi])
    fig.set_dpi(145)
    fig.canvas.draw()
    from matplotlib.text import Text
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(OUT/"tracking.png",dpi=145)
    plt.close(fig)
if __name__=="__main__":
    plot()
    tracking()
