"""Plot native contact-point counts and supported rotation for scene 94 at matched times."""
import csv
from pathlib import Path
import numpy as np
from review_nominal_skill_composition_handoff import read, sha

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/measured-rise-live-planning-route"

def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, font_manager
    from figure_style import apply_figure_style
    font_manager.fontManager.addfont("/mnt/c/Windows/Fonts/msyh.ttc")
    apply_figure_style(font="Microsoft YaHei",sizes=(12,11,10))
    with (OUT/"roll-first-second.csv").open() as f:
        table=[r for r in csv.DictReader(f) if r["world"]=="94" and int(r["ms"])<=120]
    node=read(ROOT/"project.json")["goal_execution"]["neck_contact_full_route"]
    old=(ROOT/node["collection"]).parent
    live=ROOT/"records/evaluations/measured-rise-live-planning-route"
    rows=[]
    fig,(top,bottom)=plt.subplots(2,1,figsize=(7.2,4.8),sharex=True,layout="constrained",
        gridspec_kw={"height_ratios":[1,1.7]})
    labels=["本次","历史第一遍","历史第二遍"]
    colors=["#086B82","#875623","#5F617A"]
    for j,(key,path) in enumerate(zip(("current","previous_a","previous_b"),(live/"selected-first",old/"selected-first",old/"selected-repeat"))):
        meta=read(path/"endpoint-contact.json")
        points=path/"endpoint-contact.npz"
        assert sha(points)==meta["sha256"]
        with np.load(points) as z:
            idx=np.searchsorted(z["control"],np.arange(600,607))
            np.testing.assert_array_equal(z["control"][idx],np.arange(600,607))
            point=z["constraint_points"][idx,94]
            np.testing.assert_array_equal(point>0,z["fresh"][idx,94])
        series=[r for r in table if r["release"]==key];assert len(series)==7
        for t,(r,pt) in enumerate(zip(series,point)):
            assert int(r["ground"])==bool(pt[0])
            rows.append(dict(release=key,ms=t*20,ground=int(pt[0]),head=int(pt[1]),left=int(pt[2]),right=int(pt[3]),supported_deg=r["supported_deg"]))
            top.text(t*20,2-j,str(pt[2]),ha="center",va="center",color=colors[j],
                fontweight="bold" if t==3 else "normal")
        bottom.plot(np.arange(7)*20,[float(r["supported_deg"]) for r in series],color=colors[j],
            label=labels[j],linestyle=("-","--",":")[j],marker=("o","+","x")[j],ms=5)
    top.set(yticks=[0,1,2],yticklabels=labels[::-1],ylim=(-.5,2.5),xlim=(-5,125))
    top.set_title("左脚接触点数",loc="left")
    top.tick_params(axis="x",bottom=False)
    bottom.set(xlabel="滚翻开始后的时间（毫秒）",ylabel="支撑转角（度）",xticks=np.arange(7)*20)
    bottom.axvline(60,color="#777777",ls=":",lw=.8)
    bottom.legend(loc="upper left",frameon=False)
    fig.canvas.draw()
    assert top.get_window_extent().y0>bottom.get_window_extent().y1
    fig.savefig(OUT/"scene94-contact.png",dpi=200)
    plt.close(fig)
    with (OUT/"scene94-contact.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=="__main__":
    main()
