"""Replay the 2ms release and plot right-foot motion and load on the same event clock."""
import csv
import json
import os
import mujoco
import numpy as np
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from render_getup_recovery_stages import ROOT, render_movie, plt, sha


def main():
    out=ROOT/'records/reports/getup-swing-step'
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_swing_step']
    path=ROOT/node['collection'];assert sha(path)==node['collection_sha256']
    raw=json.loads(path.read_bytes());cfg=json.loads((path.parent/'protocol.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    foot=model.geom('robot/right_foot_collision').id;root=model.body('robot/trunk_base').id
    with (out/'landing.csv').open() as f:times={(int(r['scene']),r['role']):int(r['start_ms']) for r in csv.DictReader(f)}
    receipt=json.loads((out/'verification.json').read_bytes())
    examples=[w for w in dict.fromkeys([*receipt['recovered'],404,297,677,*receipt['fixed_exposed']]) if all((w,r) in times for r in raw['branches'])][:2]
    assert len(examples)==2
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,ax=plt.subplots(2,2,figsize=(8,5),layout='constrained',sharex=True,sharey='row')
    panes={};numbers=[];labels=[];poses=[];series=[]
    for role,color,style,title in [('original-first','#526473','-','Original 1'),('original-repeat','#aa7530','--','Original 2'),('swing-step','#007979','-','Swing foot')]:
        br=raw['branches'][role];src=path.parent/role/'native-load-torque.npz';assert sha(src)==br['native_sha256']
        with np.load(src) as z:
            q=z['sample_qpos'];ids=z['worlds'];force=z['load_bw'][:,:,3]
        for col,w in enumerate(examples):
            j=np.flatnonzero(ids==w).item();start=times[w,role]//2-1
            samples=start+np.arange(-10,61)
            assert samples.min()>=0 and samples.max()<len(q)
            points=q[samples,j]
            xyz=[]
            for i,point in enumerate(points):
                data.qpos[:]=point;mujoco.mj_forward(model,data)
                if i==10:
                    forward=data.xmat[root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
                xyz.append(data.geom_xpos[foot,:2].copy())
            x=2*(samples-start);pos=1000*(np.asarray(xyz)-xyz[10])@forward
            ax[0,col].plot(x,pos,style,c=color,label=title);ax[1,col].plot(x,force[samples,j],style,c=color)
            ax[0,col].set_title(f'Scene {w}');ax[1,col].set_xlabel('Time from unloading (ms)')
            if role!='original-repeat':
                tilt=np.rad2deg(np.arccos(np.clip(1-2*(points[:,4]**2+points[:,5]**2),-1,1)))
                panes[w,role]=(points,(2*(samples+1),tilt))
    for w in examples:
        for role in ('original-first','swing-step'):
            points,clock=panes[w,role];numbers.append(w);labels.append(role);poses.append(points);series.append(clock)
    for a in ax.flat:a.axvline(0,linewidth=.7,c='.6')
    ax[0,0].set_ylabel('Foot advance (mm)');ax[1,0].set_ylabel('Right load (body weights)')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(out/'landing.png',dpi=160);plt.close(fig)
    render_movie(path.parent,out/'landing.mp4',numbers,poses,series,labels,samples=range(71))


if __name__=='__main__':main()
