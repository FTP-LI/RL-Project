"""Play two matched examples on a common event clock with original release times."""
import argparse
import os
import csv
import json
from pathlib import Path
import numpy as np
from render_getup_recovery_stages import ROOT, render_movie, sha, plt


def main():
    out=ROOT/'records/reports/getup-35-transfer'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',action='store_true')
    if parser.parse_args().trial:
        return render_trial(out)
    ledger=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_rebound']
    path=ROOT/ledger['collection']; assert sha(path)==ledger['collection_sha256']
    raw=json.loads(path.read_bytes())
    role='original-first'
    with (out/'matches.csv').open() as stream: rows=list(csv.DictReader(stream))
    part=raw['branches'][role]['chunks'][0];src=path.parent/role/part['file']
    assert sha(src)==part['sha256']
    with np.load(src) as z:q=z['qpos']
    poses=[];series=[];scenes=[];labels=[]
    for scene in (404,677):
        matches=[r for r in rows if r['role']==role and int(r['scene'])==scene]
        def dist(r):
            return sum(((float(r['reference_'+n])-float(r[n]))/den)**2 for n,den in [('tilt',3),('speed',30),('neck',.15)])
        row=min(matches,key=dist)
        for w,clock,label in [(scene,row['scene_ms'],'focus'),(int(row['reference']),row['reference_ms'],'recovered')]:
            k=int(clock)//20-1
            idx=np.arange(k-6,k+26)
            points=q[idx,w];poses.append(points);scenes.append(w);labels.append(label)
            tilt=np.degrees(np.arccos(np.clip(1-2*(points[:,4]**2+points[:,5]**2),-1,1)))
            series.append(((idx+1)*20,tilt))
    render_movie(path.parent,out/'matched.mp4',scenes,poses,series,labels,samples=range(32))
    print('scenes',scenes)


def render_trial(out):
    n=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_35_transfer']
    path=ROOT/n['collection'];assert sha(path)==n['collection_sha256']
    raw=json.loads(path.read_bytes())
    with (out/'aligned.csv').open() as stream:rows=list(csv.DictReader(stream))
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,2,figsize=(8,5),layout='constrained',sharex=True,sharey='row')
    poses=[];series=[];scenes=[];labels=[]
    examples=json.loads((out/'verification.json').read_bytes())['recovered']
    first=next(iter(examples),297);other=404 if first!=404 else 677
    for col,w in enumerate((first,other)):
        for role,color,style,name in [('original-first','#526473','-','Original 1'),('original-repeat','#a5732e','--','Original 2'),('hip-yaw','#007979','-','Hip yaw pulse')]:
            seq=[r for r in rows if r['role']==role and int(r['scene'])==w]
            for ax,metric in zip(axes[:,col],('right_hip_yaw','tilt')):
                ax.plot([int(r['aligned_ms']) for r in seq],[float(r[metric]) for r in seq],style,c=color,label=name)
                ax.axvline(0,color='.75',lw=.5) if role=='original-first' else None
            if role=='original-repeat':continue
            br=raw['branches'][role];part=br['chunks'][0];src=path.parent/role/part['file']
            assert sha(src)==part['sha256']
            with np.load(src) as z:q=z['qpos'][:,w]
            angle=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            k=np.flatnonzero(angle<=35)[0];idx=np.arange(k-6,k+31)
            poses.append(q[idx]);series.append(((idx+1)*20,angle[idx]));scenes.append(w);labels.append(role)
        axes[0,col].set_title(f'Scene {w}')
        axes[1,col].set_xlabel('Time from 35 deg (ms)')
    axes[0,0].set_ylabel('Right hip yaw (rad)');axes[1,0].set_ylabel('Tilt (deg)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(out/'trial.png',dpi=160);plt.close(fig)
    render_movie(path.parent,out/'trial.mp4',scenes,poses,series,labels,samples=range(37))


if __name__=='__main__':
    main()
