"""Render a time-aligned comparison from saved poses and verified tilt curves."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from render_getup_recovery_stages import ROOT, render_movie, plt, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-retry',action='store_true')
    parser.add_argument('--right-side',action='store_true')
    args=parser.parse_args();retry=args.official_retry or args.right_side
    key='getup_official_retry' if retry else 'getup_rebound'
    if args.right_side:key='getup_side_retry'
    candidate='official-retry' if retry else 'late-neck'
    output=ROOT/'records/reports'/key.replace('_','-')
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    path=ROOT/n['collection']
    raw=json.loads(path.read_bytes())
    with (output/'curves.csv').open() as f:rows=list(csv.DictReader(f))
    scores=json.loads((output/'verification.json').read_bytes())
    first=next(iter(scores['recovered']),404)
    other=297 if first!=297 else 677
    if args.right_side:
        with (output/'switches.csv').open() as f: exposed=[int(row['scene']) for row in csv.DictReader(f)]
        first=428 if 428 in exposed else exposed[0]
        other=next((w for w in exposed if w!=first),562 if first!=562 else 836)
    scenes=[first,first,other,other]
    roles=['original-first',candidate]*2
    poses=[];series=[]
    for w,r in zip(scenes,roles):
        chunks=[]
        for part in raw['branches'][r]['chunks']:
            src=path.parent/r/part['file']
            assert sha(src)==part['sha256']
            with np.load(src) as z:chunks.append(z['qpos'][:,w])
        points=np.concatenate(chunks)
        poses.append(points)
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(points[:,4]**2+points[:,5]**2),-1,1)))
        series.append((20*np.arange(1,1+len(tilt)),tilt))
    render_movie(path.parent,output/'rebound.mp4',scenes,poses,series,roles,
                 [*range(0,40,3),*range(40,150),*range(159,450,10)])
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,figsize=(7.6,4.8),sharex=True,sharey=True,layout='constrained')
    for w,ax in zip([first,other],axes):
        for r,color,style,label in [('original-first','#4f6270','-','Original 1'),('original-repeat','#a77328','--','Original 2'),(candidate,'#007777','-','Official get-up retry' if retry else 'Delayed neck release')]:
            sel=[v for v in rows if v['scene']==str(w) and v['role']==r]
            x=np.array([int(v['release_ms'])/1000 for v in sel]);y=[float(v['tilt_deg']) for v in sel]
            ax.plot(x,y,style,c=color,label=label,lw=1.8)
            modified=[t for t,v in zip(x,sel) if v['changed']=='1']
            for t in modified:
                ax.axvspan(t-.02,t,color='#4285c4',alpha=.10,linewidth=0)
        ax.set_title(f'Scene {w}',loc='left')
        ax.axhline(15,color='#555555',lw=.7,ls=':')
        ax.set_ylabel('Tilt (deg)')
        ax.set_xlim(0,3.5);ax.set_ylim(0,120)
    axes[-1].set_xlabel('Time since release (s)')
    axes[0].legend(loc='upper right',frameon=False)
    fig.savefig(output/'tilt.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
