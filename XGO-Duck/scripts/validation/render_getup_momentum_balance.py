"""Render the first 260 ms at physics resolution, then follow the same scenes to 9 s."""
import argparse
import csv
import os
import json
import numpy as np
from render_getup_recovery_stages import ROOT, render_movie, plt, sha

OUT=ROOT/'records/reports/getup-momentum-balance'


def main():
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    def read(name):
        with (OUT/name).open() as stream:
            return list(csv.DictReader(stream))
    native=read('native-momentum.csv')
    impulse=read('contact-impulse.csv')
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8,5.4),layout='constrained',sharex=True)
    for fail,success,color in [(297,798,'#2566a3'),(677,344,'#bd5719')]:
        def values(rows,scene,key):
            return np.array([float(r[key]) for r in rows if r['scene']==str(scene) and r['role']=='original-first'])
        t=values(native,fail,'ms')
        delta=values(native,success,'tilt_deg')-values(native,fail,'tilt_deg')
        label=f'{success} minus {fail}'
        ax.plot(t[10:],(delta[:-10]-delta[10:])/.020,color=color,label=label)
        end=values(impulse,fail,'end_ms')
        bx.plot(end-10,1000*(values(impulse,success,'head_Nms')-values(impulse,fail,'head_Nms')),marker='o',color=color,label=label)
    ax.axhline(20,color='gray',ls='--',lw=1)
    ax.set_ylabel('20 ms tilt-rate gap (deg/s)')
    bx.set_ylabel('Head impulse gap (mN m s)')
    bx.set_xlabel('Time since release (ms)')
    for a in (ax,bx):
        a.axhline(0,color='gray',lw=.7)
        a.axvspan(80,100,color='gray',alpha=.12)
        a.set_xlim(0,260)
    ax.legend(frameon=False)
    fig.savefig(OUT/'release.png',dpi=160)
    plt.close(fig)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--velocity-gate',action='store_true')
    family='getup_release_velocity' if parser.parse_args().velocity_gate else 'getup_momentum_balance'
    out=ROOT/'records/reports'/family.replace('_','-')
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][family]
    path=ROOT/node['collection']
    raw=json.loads(path.read_bytes())
    scores=json.loads((out/'verification.json').read_bytes())
    other=next((w for w in scores['recovered']+[404] if w!=297),404)
    if family=='getup_release_velocity':other=672
    scenes=[297,297,other,other];roles=['original-first','release-command']*2
    times=np.array([*range(2,42,10),*range(42,122,2),*range(122,402,10),*range(420,1020,20),*range(1100,9100,100)])
    if family=='getup_release_velocity':
        times=np.array([*range(20,1020,20),*range(1100,9100,100)])
    poses=[];series=[]
    for w,role in zip(scenes,roles):
        br=raw['branches'][role];folder=path.parent/role
        source=folder/'native-load-torque.npz'
        assert sha(source)==br['native_sha256']
        with np.load(source) as z:
            native_q=z['sample_qpos'][:,list(z['worlds']).index(w)] if w in z['worlds'] else None
        parts=[]
        for chunk in br['chunks']:
            src=folder/chunk['file'];assert sha(src)==chunk['sha256']
            with np.load(src) as z: parts.append(z['qpos'][:,w])
        long_q=np.concatenate(parts)
        points=np.array([native_q[t//2-1] if native_q is not None and t<=400 else long_q[t//20-1] for t in times])
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(points[:,4]**2+points[:,5]**2),-1,1)))
        poses.append(points);series.append((times,tilt))
    render_movie(path.parent,out/'command.mp4',scenes,poses,series,roles,range(len(times)))


if __name__=='__main__':main()
