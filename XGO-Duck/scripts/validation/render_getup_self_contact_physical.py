"""Show the two fixed scenes from release through final roll admission, with common times."""
import numpy as np
from review_getup_self_contact_physical import run_protocol
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from review_roll_landing_net_progress import read_window
from test_getup_self_contact_physical import route,KEY,REPORT,ROLES
from render_getup_recovery_stages import plt
try:
    from kernel import apply_figure_style
except ImportError:
    apply_figure_style=None


NAMES=('Current route','Raw path 1','Raw path 2','Collision-aware')


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY];src=route.ROOT/node['collection']
    col=route.read(src,node['collection_sha256']);cfg=run_protocol(src.parent,node,col)
    receipts=route.read(src.parent/'supported-receipts.json',col['support_receipts_sha256'])
    dose={(r['role'],r['control'],r['world']):True for r in receipts if abs(r['peak_difference_rad'])>1e-5}
    steps=np.unique(np.r_[np.arange(100,175,5),np.arange(175,326),np.arange(326,601,5),600])
    indicator='Path active'
    if col.get('adjustment_sha256') and col.get('late_control') is not None:
        late=col['late_control']
        samples=route.read(src.parent/'settled-leg-adjustment.json',col['adjustment_sha256'])
        dose={(ROLES[-1],r['control'],r['world']):True for r in samples if r['peak_delivered_rad']>3e-5}
        indicator='Leg correction'
        if samples and 'nominal_rad' in samples[0] and 'upright_transfer' not in cfg:
            nominal={(r['control'],r['world']):r['nominal_rad'] for r in samples if r['role']==ROLES[1]}
            dose={(r['role'],r['control'],r['world']):True for r in samples
                  if r['role']==ROLES[-1] and np.max(abs(np.asarray(r['nominal_rad'])-nominal[r['control'],r['world']]))>3e-5}
            indicator='New target'
        if {'knee_cap_rad','braking_cap_rad'}.intersection(cfg.get('support_path',{})):
            import csv
            braking='braking_cap_rad' in cfg['support_path']
            rearward='rearward_m' in cfg['support_path']
            transfer='upright_transfer' in cfg
            trace=REPORT/('delivered-transfer.csv' if transfer else 'delivered-rearward.csv' if rearward else 'delivered-braking.csv' if braking else 'delivered-knee-change.csv')
            import hashlib
            expected=route.read(REPORT/'target-verdict.json')['trace_sha256']
            raw=trace.read_bytes();lf=raw.replace(b'\r\n',b'\n')
            assert expected in {hashlib.sha256(x).hexdigest() for x in (raw,lf,lf.replace(b'\n',b'\r\n'))}
            with trace.open() as f:
                dose={(r['role'],int(r['control']),int(r['world'])):True for r in csv.DictReader(f)}
            indicator='Support path hip yaw' if 'path-hip-yaw' in ROLES else 'Measured path' if 'measured_entry_paths' in cfg else 'Head load gate' if 'head_limit_bw' in cfg.get('upright_transfer',{}) else 'Speed gate' if 'speed_by_role' in cfg.get('upright_transfer',{}) else 'Earlier path' if 'early_settled_dwell' in cfg else 'Dwell change' if 'shortened_dwell' in cfg else 'Earlier entry' if transfer and 'tilt_by_role' in cfg['upright_transfer'] else 'Stand blend' if transfer else 'COM target' if rearward else 'Ankle braking' if braking else 'Knee change'
            if cfg.get('upright_transfer', {}).get('candidate_consecutive') == 1:
                indicator = 'First supported sample'
        steps=np.unique(np.r_[np.arange(100,late-10,10),np.arange(late-10,late+86),np.arange(late+86,540,5),np.arange(540,576),np.arange(576,601,3),600])
    if 'shortened_dwell' in cfg:
        steps=np.unique(np.r_[np.arange(100,321,10),np.arange(321,456),np.arange(456,541,5),np.arange(541,577),np.arange(577,601,3),600])
    states=[]
    for role in ROLES:
        run=dict(prefix=col['prefix'],role=role,branch=col['branches'][role])
        states.append(read_window(src.parent,run,[428,223],100,600,('qpos','head_contact','original_feet')))
    # The immutable comparison snapshot is restored at 175. Use its source trajectory up to that frame.
    for branch in states[1:]:
        for field in branch:branch[field][:76]=states[0][field][:76]
    if col.get('late_control') is not None:
        # Repeated and shortened branches restore the first full-dwell state at control 331.
        for branch in states[2:]:
            for field in branch:
                branch[field][:late-100+1] = states[1][field][:late-100+1]
    model=Scene(configured(cfg).scene,device='cpu').compile();sim=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.51;cam.elevation=-13
    path=REPORT/'same-start.mp4';writer=imageio_ffmpeg.write_frames(str(path),(1280,416),fps=18,codec='libx264');writer.send(None)
    try:
        with mujoco.Renderer(model,height=144,width=304) as ren:
            for k in steps:
                canvas=Image.new('RGB',(1280,416),'#172832');draw=ImageDraw.Draw(canvas)
                for j,tr in enumerate(states):
                    for i,w in enumerate((428,223)):
                        x=8+320*j;y=208*i;ix=k-100;q=tr['qpos'][ix,i]
                        sim.qpos[:]=q;mujoco.mj_forward(model,sim);a,b,c,d=q[3:7]
                        cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        tilt=np.degrees(np.arccos(np.clip(1-2*(b*b+c*c),-1,1)))
                        cam.lookat[:]=[q[0],q[1],.085];ren.update_scene(sim,camera=cam)
                        canvas.paste(Image.fromarray(ren.render()),(x,y+25))
                        label=NAMES[j]
                        draw.text((x,y+6),f'{label}  Scene {w}  Step {k}',fill='white')
                        draw.text((x,y+173),f'Height {1000*q[2]:.1f} mm   Tilt {tilt:.1f} deg',fill='white')
                        touched=int(dose.get((ROLES[j],k-1,w),False))
                        draw.text((x,y+188),f'Feet {int(tr["original_feet"][ix,i].sum())}   Head {int(tr["head_contact"][ix,i])}   {indicator} {touched}',fill='white')
                writer.send(canvas.tobytes())
    finally:writer.close()
    dec=imageio_ffmpeg.read_frames(str(path));meta=next(dec);assert sum(1 for _ in dec)==len(steps) and meta['fps']==18
    route.write(REPORT/'video-check.json',dict(frames=len(steps),fps=18,worlds=[428,223],first_state=int(steps[0]),last_state=int(steps[-1]),indicator=indicator,sha256=route.sha(path)))
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,1,figsize=(7,4.6),layout='constrained',sharex=True)
    for role,tr,label in zip(ROLES,states,NAMES):
        q=tr['qpos'][:,0];axes[0].plot(range(100,601),1000*q[:,2],label=label)
        axes[1].plot(range(100,601),np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1))))
    axes[0].axhline(119.158,color='.5',ls=':');axes[1].axhline(15,color='.5',ls=':')
    axes[0].set_ylabel('Trunk height (mm)');axes[1].set_ylabel('Trunk tilt (deg)');axes[1].set_xlabel('Control step')
    axes[0].legend(frameon=False);fig.savefig(REPORT/'scene428.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
