"""Show two paired comparisons on one release clock, slowing the first two seconds."""
import argparse
import csv
import json
import os
import numpy as np
from render_getup_recovery_stages import ROOT,render_movie,plt,sha

OUT=ROOT/'records/reports/getup-paired-route'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pivot',action='store_true')
    pivot=parser.parse_args().pivot
    key='getup_planted_pivot' if pivot else 'getup_paired_route'
    out=ROOT/'records/reports'/key.replace('_','-')
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    p=ROOT/node['collection'];raw=json.loads(p.read_bytes())
    with (out/'paired-attribution.csv').open() as f: right=next(r for r in csv.DictReader(f) if r['group']=='right-in-both')
    gain=right['gained'].split();loss=right['lost'].split()
    w=int((gain or loss or ['428'])[0])
    scenes=[297,297,w,w];roles=['original-first','velocity-only','velocity-only','release-command']
    times=np.array([*range(20,2020,20),*range(2100,4100,100),*range(4200,9200,200)])
    if pivot:
        d=json.loads((p.parent/'pivot-control.json').read_bytes())
        selected=[r['scene'] for r in d['selection'] if r['eligible']]
        first=428 if 428 in selected else next(iter(selected),428)
        other=next((w for w in selected if w!=first),297)
        scenes=[first,first,other,other];roles=['paired-route','release-command']*2
        times=np.array([*range(20,1500,100),*range(1500,5020,20),*range(5100,9100,100)])
    arrays=[];labels=[]
    for scene,role in zip(scenes,roles):
        parts=[]
        for chunk in raw['branches'][role]['chunks']:
            src=p.parent/role/chunk['file'];assert sha(src)==chunk['sha256']
            with np.load(src) as z:parts.append(z['qpos'][:,scene])
        q=np.concatenate(parts)[times//20-1]
        tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
        arrays.append(q);labels.append((times,tilt))
    render_movie(p.parent,out/'paired.mp4',scenes,arrays,labels,roles,range(len(times)))
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,figsize=(7.4,4.9),layout='constrained',sharex=True)
    for i,ax in enumerate(axes):
        for k in (2*i,2*i+1):ax.plot(times/1000,labels[k][1],label=roles[k])
        ax.axhline(15,ls=':',lw=1,color='gray');ax.legend(frameon=False)
        ax.set_title(f'Scene {scenes[2*i]}',loc='left');ax.set_ylabel('Tilt (deg)')
    axes[-1].set_xlabel('Time after release (s)')
    fig.savefig(out/'paired.png',dpi=150);plt.close(fig)
    print('video scenes',scenes)


if __name__=='__main__':main()
