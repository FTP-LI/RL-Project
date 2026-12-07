"""Extract and plot a solved-force example for a scene that missed admission in both replays."""
import csv
from pathlib import Path

import numpy as np

from score_roll_midturn_forces import ROOT,STAGE,pitch


def extract(folder):
    world=21
    source=ROOT/"records/evaluations"/STAGE/"selected-repeat"/"original-a"
    with np.load(source/"solver-window.npz") as z:
        t=z["elapsed_ms"]
        load=z["normal_bw"][:,world,0]
        h=z["normal_bw"][:,world,1]
        fine=(pitch(z["after"][:,world])-pitch(z["before"][:,world])+np.pi)%(2*np.pi)-np.pi
        endpoints=z["ground_contact"][1:,world].astype(bool)
        body=pitch(z["quaternion"][:,world])
        coarse=(np.diff(body)+np.pi)%(2*np.pi)-np.pi
        sampled=np.degrees(np.maximum(coarse,0)*~endpoints)
        detailed=np.degrees(np.maximum(fine,0)*(load<=.01))
    with (folder/"world21-force-clock.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("ms","normal_bw","head_bw","endpoint_contact","official_air_deg","fine_unloaded_deg"))
        for i,ms in enumerate(t):
            edge=(i+1)%20==0
            writer.writerow([ms,load[i],h[i],int(endpoints[i//20]) if edge else "",sampled[i//20] if edge else "",detailed[i]])
    delta=sampled-detailed.reshape(-1,20).sum(axis=1)
    best=int(np.argmax(delta))
    print("state",619+best+1,"ms",t[20*best+19],"coarse",sampled[best],"fine",detailed[20*best:20*best+20].sum(),
          "loaded samples",sum(load[20*best:20*best+20]>.01))


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_style import apply_figure_style
    apply_figure_style(sizes=(11,10,9))
    with (folder/"world21-force-clock.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    times=np.array([int(r["ms"]) for r in rows])
    load=np.array([float(r["normal_bw"]) for r in rows])
    edges=[r for r in rows if r["endpoint_contact"]]
    t=np.array([int(r["ms"]) for r in edges])
    g=np.array([int(r["endpoint_contact"]) for r in edges])
    coarse=np.array([float(r["official_air_deg"]) for r in edges])
    fine=np.array([float(r["fine_unloaded_deg"]) for r in rows])
    best=int(np.argmax(coarse-fine.reshape(-1,20).sum(axis=1)))
    end=t[best]
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8,5.1),layout="constrained")
    zoom=(times>end-61)&(times<=end+40)
    ax.plot(times[zoom],load[zoom],color="#126578",lw=1.9,label="Total normal force")
    ax.axhline(.01,lw=.9,ls="--",color="#675e57",label="1% body weight")
    for ti in t[(t>=end-60)&(t<=end+40)&(g==0)]:
        ax.axvline(ti,lw=1,ls=":",color="#a44a17")
    ax.plot([],[],lw=1,ls=":",color="#a44a17",label="No contact at 20 ms read")
    ax.axvspan(end-20,end,alpha=.13,color="#e4a44a")
    ax.set(xlabel="Time since roll entry (ms)",ylabel="Force / body weight",title="Scene 21 | Force within a control interval")
    ax.set_ylim(top=max(load[zoom])*1.35)
    ax.legend(loc="upper left",ncol=3,fontsize=8)
    bx.step(np.r_[380,t],np.r_[0,np.cumsum(coarse)],where="post",color="#a44a17",label="20 ms endpoint rule")
    bx.plot(times,np.cumsum(fine),color="#126578",label="1 ms low-force samples")
    bx.axvspan(end-20,end,alpha=.13,color="#e4a44a")
    bx.set(xlabel="Time since roll entry (ms)",ylabel="Cumulative angle (degrees)",title="Forward rotation counted as unsupported")
    bx.legend(loc="upper left")
    fig.savefig(folder/"world21-force-clock.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--from-csv",action="store_true")
    args=parser.parse_args()
    output=ROOT/"records/reports"/STAGE
    if not args.from_csv:extract(output)
    plot(output)
