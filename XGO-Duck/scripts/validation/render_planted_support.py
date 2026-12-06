"""Render the near-floor support hull and the whole-body COM from the actual and fitted poses."""
import json
import os
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from render_getup_recovery_stages import plt
from check_getup_planted_shift import OUT,ROOT


def main():
    with np.load(OUT/'waypoint-poses.npz') as z:q=z['428'][[0,-1]]
    cfg=json.loads((ROOT/'configs/experiments/getup_paired_route.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    trunk=model.body('robot/trunk_base').id
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(1,2,sharex=True,sharey=True,figsize=(8.2,4.1),layout='constrained')
    for i,ax in enumerate(axes):
        data.qpos[:]=q[i];mujoco.mj_forward(model,data)
        if i==0:origin=data.subtree_com[trunk,:2].copy()
        combined=[]
        for name,color in [('left','#3372a3'),('right','#bd622e')]:
            g=model.geom('robot/'+name+'_foot_collision').id;m=model.geom_dataid[g];a=model.mesh_vertadr[m]
            v=model.mesh_vert[a:a+model.mesh_vertnum[m]]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
            low=v[v[:,2]<=v[:,2].min()+.001,:2];xy=(low-origin)*1000;combined.extend(xy)
            ax.scatter(*xy.T,s=10,c=color,label=name+' foot')
        xy=np.array(combined);h=ConvexHull(xy);poly=xy[h.vertices]
        ax.fill(*poly.T,color='#6b918c',alpha=.22)
        ax.plot(*np.vstack([poly,poly[0]]).T,color='#526d69',lw=1.)
        ax.scatter(*((data.subtree_com[trunk,:2]-origin)*1000),marker='X',s=85,c='black',label='COM')
        ax.set_aspect('equal',adjustable='box');ax.set_xlabel('World x offset (mm)')
        ax.set_title(('Simulated pose, 1.5 s','Kinematic endpoint')[i])
    axes[0].set_ylabel('World y offset (mm)');axes[1].legend(frameon=False,loc='upper right')
    fig.savefig(OUT/'sole-support.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
