"""Display front-foot load fraction and the corresponding longitudinal/lateral motion at matched times."""
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style
from verify_pressure_share import OUT


def main(planar=False,patch=False):
    planar=planar or patch
    folder=OUT.with_name("getup-pressure-patch") if patch else OUT.with_name("getup-pressure-planar") if planar else OUT
    candidate="contact-patch-pressure" if patch else "planar-pressure-share" if planar else "pressure-share"
    with (folder/"front-load-response.csv").open() as f:shares=list(csv.DictReader(f))
    with (folder/"pressure-and-body.csv").open() as f:body=list(csv.DictReader(f))
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig,axes=plt.subplots(2,3,figsize=(10,5.3),layout="constrained",sharex=True)
    for i,w in enumerate(("47","133")):
        for j,(key,source,title) in enumerate((("front_share",shares,"Front foot / both feet"),("forward_speed",body,"Forward COM speed (m/s)"),("lateral_speed",body,"Lateral COM speed (m/s)"))):
            ax=axes[i,j]
            for role,label,color,ls in (("original-a","Original A","#277596","-"),("original-b","Original B","#20272b","--"),(candidate,"Candidate","#b35625","-")):
                rows=[r for r in source if r["world"]==w and r["role"]==role and int(r["ms"])<=200]
                ax.plot([int(r["ms"]) for r in rows],[float(r[key]) if r[key] else np.nan for r in rows],label=label,color=color,ls=ls,lw=1.4)
            if j==0:ax.set_ylabel(f"Scene {w}");ax.set_ylim(0,1)
            if i==0:ax.set_title(title)
            if i==1:ax.set_xlabel("Time from first change (ms)")
            if j:ax.axhline(0,color="#999",lw=.6)
    axes[0,0].legend(fontsize=8);fig.savefig(folder/"first-transfer-response.png",dpi=240);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--planar",action="store_true");p.add_argument("--patch",action="store_true");main(**vars(p.parse_args()))
