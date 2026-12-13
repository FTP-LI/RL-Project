"""Plot command drift and trunk angle after the physical handoff checkpoint."""
import csv
from review_online_handoff_snapshot import OUT
from render_getup_early_blend import apply_figure_style,plt

def main():
    apply_figure_style(sizes=(11,10,9))
    with (OUT/"trace.csv").open() as f:rows=list(csv.DictReader(f))
    cases=[316,672,677]
    fig,axes=plt.subplots(3,2,figsize=(10,7.3),layout="constrained")
    for i,w in enumerate(cases):
        sub=[r for r in rows if int(r["world"])==w]
        for key,c,style,label in (("a","#276589","-","Replay A"),("b","#b64b23","--","Replay B")):
            axes[i,0].plot([int(r["state_step"]) for r in sub],[float(r["tilt_"+key+"_deg"]) for r in sub],
                           color=c,ls=style,label=label)
        axes[i,1].plot([int(r["command_step"]) for r in sub],[float(r["peak_target_delta_rad"])*1000 for r in sub],
                       color="#64357e",lw=1.6)
        axes[i,0].axhline(15,color="0.4",ls=":",lw=1.)
        axes[i,0].set(ylabel="Tilt (deg)",title=f"Case {w}  |  Trunk tilt")
        axes[i,1].set(ylabel="Max difference (mrad)",title=f"Case {w}  |  Motor target difference")
        for ax in axes[i]:
            ax.set_xlim(330,550)
            ax.set_ylim(0,max(ax.get_ylim()[1],0.01)*1.35)
            ax.axvline(401,color="0.5",lw=.8,ls=":")
        if i==2:
            axes[i,0].set_xlabel("State step (20 ms)")
            axes[i,1].set_xlabel("Command step (20 ms)")
    axes[0,0].legend(ncol=2,loc="upper center",fontsize=8)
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
    fig.savefig(OUT/"replay.png",dpi=145)
    plt.close(fig)
if __name__=="__main__":main()
