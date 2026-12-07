"""Show one shared entrance in three columns and retain both helpful and harmful outcomes."""
import csv
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from review_roll_landing_net_progress import read_window
from test_supine_roll_actor import route,ROLES,KEY,REPORT
from render_getup_recovery_stages import plt
from kernel import apply_figure_style

def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    run=route.read(src,node['collection_sha256']);cfg=route.read(src.parent/'protocol.json')
    result=route.read(REPORT/'decision.json')
    with (REPORT/'world-results.csv').open() as f:rows=list(csv.DictReader(f))
    pool=sorted(int(r['world']) for r in rows if r['role']==ROLES[-1] and r['actual_pose']=='supine' and int(r['entered']))
    worlds=[];labels=[]
    for key,desc in [('supine_gains','New landing'),('supine_losses','Lost landing')]:
        if result[key]:worlds.append(min(result[key]));labels.append(desc)
    for w in pool:
        if len(worlds)==2:break
        if w not in worlds:worlds.append(w);labels.append('Shared entrance')
    steps=np.unique(np.r_[np.arange(591,601,3),np.arange(600,686),np.arange(687,826,3),np.arange(830,1101,10)])
    last=min(1100,min(b['controls'] for b in run['branches'].values()))
    steps=steps[steps<=last]
    states=[]
    for role in ROLES:
        branch=run['branches'][role]
        states.append(read_window(src.parent,dict(prefix=run['prefix'],role=role,branch=branch),worlds,591,last,
            ('qpos','ground_contact','head_contact','original_feet','roll_phase')))
    for other in states[1:]:
        for name in other:other[name][:10]=states[0][name][:10]
    model=Scene(configured(cfg).scene,device='cpu').compile()
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.53;cam.elevation=-14
    path=REPORT/'matched-rolls.mp4';writer=imageio_ffmpeg.write_frames(str(path),(960,400),fps=20,codec='libx264');writer.send(None)
    try:
        with mujoco.Renderer(model,height=144,width=304) as render:
            for k in steps:
                frame=Image.new('RGB',(960,400),'#14252d');draw=ImageDraw.Draw(frame)
                for c,tr in enumerate(states):
                    for j,w in enumerate(worlds):
                        idx=k-591;x=320*c+8;y=200*j;q=tr['qpos'][idx,j]
                        a,b,cq,d=tr['qpos'][9,j,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*cq),1-2*(cq*cq+d*d)))
                        cam.lookat[:]=[q[0],q[1],.09];data.qpos[:]=q;mujoco.mj_forward(model,data)
                        render.update_scene(data,camera=cam);frame.paste(Image.fromarray(render.render()),(x,y+22))
                        who=('Learned 1','Learned 2','Official after supine')[c]
                        draw.text((x,y+4),f'{who}   {labels[j]}   Scene {w}',fill='white')
                        draw.text((x,y+171),f'Step {k}    {(k-600)*20:+d} ms    Head {int(tr["head_contact"][idx,j])}    Feet {int(tr["original_feet"][idx,j].sum())}',fill='white')
                writer.send(frame.tobytes())
    finally:writer.close()
    decoded=imageio_ffmpeg.read_frames(str(path));info=next(decoded);assert sum(1 for _ in decoded)==len(steps) and info['fps']==20
    route.write(REPORT/'video-check.json',dict(worlds=worlds,selection=labels,frames=len(steps),fps=20,sha256=route.sha(path)))
    names=list(cfg['seven_command']['groups'])
    apply_figure_style(sizes=(10,9,8))
    fig,ax=plt.subplots(figsize=(7.6,3.3),layout='constrained')
    for i,role in enumerate(ROLES):
        admission=result['roles'][role]['admission']
        if admission is None:continue
        values=[admission[n] for n in names]
        ax.plot(np.arange(len(names)),values,marker=['o','s','D'][i],label=['Learned 1','Learned 2','Posture-routed'][i])
    ax.axhline(122,ls=':',color='0.4');ax.set_ylabel('Admitted scenes out of 128')
    ax.set_xticks(range(len(names)),names,rotation=14);ax.legend(frameon=False,ncol=3)
    fig.savefig(REPORT/'command-admission.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
