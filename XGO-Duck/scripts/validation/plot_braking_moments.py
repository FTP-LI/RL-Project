"""Compare the velocity benefit with the angular impulse of horizontal and vertical ground contact."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style

ROOT=Path(__file__).resolve().parents[2]


def main(counter_moment):
    folder=ROOT/"records/reports"/("getup-braking-moment" if counter_moment else "getup-outward-force")
    role="braking-moment" if counter_moment else "outward-force"
    def read(file):
        with (folder/file).open() as f:return list(csv.DictReader(f))
    speed=read("outward-impulse.csv");tipping=[r for r in read("tipping-impulse.csv") if r["axis"]=="outward"]
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig,axes=plt.subplots(2,3,figsize=(10.5,5.4),layout="constrained",sharex=True)
    for i,world in enumerate(("133","47")):
        lookup=lambda data,arm:[r for r in data if r["world"]==world and r["role"]==arm]
        ys=lookup(speed,role);base=lookup(tipping,"original-a");cand=lookup(tipping,role)
        if not ys or not cand:continue
        t=[int(r["ms"]) for r in ys]
        axes[i,0].plot(t,[float(r["outward_speed_difference_m_s"]) for r in ys],color="#276885")
        axes[i,1].plot(t,[float(b["lean_deg"])-float(a["lean_deg"]) for a,b in zip(base,cand)],color="#ad5728")
        for key,label,color,style in (("tangent_Nms","Horizontal force","#276885","-"),("normal_Nms","Vertical force","#ad5728","-"),
                                      ("momentum_change_Nms","Measured total","#32393c","--")):
            axes[i,2].plot(t,[1000*(float(b[key])-float(a[key])) for a,b in zip(base,cand)],label=label,color=color,ls=style)
        axes[i,0].set_ylabel("Scene "+world)
        for ax in axes[i]:ax.axhline(0,color="#999",lw=.6)
    for ax,title in zip(axes[0],("Outward COM speed (m/s)","Outward lean (deg)","Tipping impulse (mN m s)")):ax.set_title(title)
    for ax in axes[-1]:ax.set_xlabel("Time from first change (ms)")
    axes[0,2].legend(fontsize=7)
    fig.suptitle("Candidate minus original A")
    fig.savefig(folder/"braking-and-tipping.png",dpi=200);plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--counter-moment",action="store_true");main(p.parse_args().counter_moment)
