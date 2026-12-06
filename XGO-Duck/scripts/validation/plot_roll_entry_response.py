"""Show success-reference minus difficult-scene signals in two repeated roll entries."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from review_roll_entry_response import report

def main():
    try:
        from kernel import apply_figure_style
    except ImportError:
        plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    else:
        apply_figure_style(sizes=(11,9,8))
    meta=json.loads((report/'collection-meta.json').read_bytes())
    with np.load(report/'entry-response.npz') as f:
        data=dict(f)
    joint=data['joint_names'].tolist().index('left_knee')
    addr=meta['qpos_joint_addresses'][joint]
    worlds=data['worlds'].tolist();ref,miss=map(worlds.index,(874,103))
    fig,axes=plt.subplots(2,2,figsize=(8.8,5.5),sharex=True,sharey='row',layout='constrained')
    for col,role in enumerate(('selected-first','selected-repeat')):
        mask=data['role']==role
        t=data['time'][mask,miss];ms=1000*(t-t[0]+np.median(np.diff(t)))
        for ax,signals in zip(axes[:,col],[
                [('Target','target',joint),('Measured','qpos',addr)],
                [('Head','load_bw',1),('Left foot','load_bw',2),('Right foot','load_bw',3)]]):
            for label,key,idx in signals:
                y=data[key][mask]
                ax.plot(ms,y[:,ref,idx]-y[:,miss,idx],label=label,lw=1.3)
            ax.axhline(0,color='0.5',lw=.6);ax.axvline(220,color='0.35',lw=.8,ls=':')
            ax.set_xlim(0,400)
        axes[0,col].set_title(f'Repeat {col+1}')
        axes[1,col].set_xlabel('Time after roll request (ms)')
    axes[0,0].set_ylabel('Left knee difference (rad)');axes[1,0].set_ylabel('Normal load difference (BW)')
    for row in axes:row[0].legend(frameon=False,ncol=3,loc='upper left',bbox_to_anchor=(.50,1.16),fontsize=8)
    fig.savefig(report/'entry-response.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    main()
