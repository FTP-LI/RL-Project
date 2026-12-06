"""Render the full get-up interval from native poses, with an event-aligned inset plot."""
import argparse
import csv
from pathlib import Path
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mjlab.scene import Scene
from analyze_getup_release_turn import ROOT,read,sha
from preflight_nominal_timestep_low_friction import configured


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path)
    ap.add_argument('--knee',action='store_true',help='Compare parent and knee pulse for 297 and 677')
    ap.add_argument('--neck-limit',action='store_true',help='Render the conditional neck target limit and its original control')
    ap.add_argument('--paired-outcomes',action='store_true',help='Show recovered 404 and affected 531 from the neck experiment')
    args=ap.parse_args()
    if args.paired_outcomes and not args.neck_limit:
        ap.error('--paired-outcomes requires --neck-limit')
    out=args.out
    if args.knee or args.neck_limit:
        render_comparison(out,args.neck_limit,args.paired_outcomes)
        return
    with (out/'timeline.csv').open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['branch']=='original-first']
    scenes=[297,798,677,344]
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout='constrained')
    series={}
    for i,w in enumerate(scenes):
        rs=[r for r in rows if r['scene']==str(w)]
        time=np.array([int(r['release_ms']) for r in rs]);angle=np.array([float(r['tilt_deg']) for r in rs])
        k=np.flatnonzero(angle<=35)[0]
        ax=axs[i//2];rel=time-time[k];sel=(rel>=-180)&(rel<=360)
        ax.plot(rel[sel],angle[sel],label=str(w),linestyle=['-','--'][i%2])
        series[w]=(time,angle)
    for ax in axs:
        ax.axhline(15,color='gray',ls=':',lw=1);ax.axvline(0,color='gray',lw=.6)
        ax.set_xlabel('Time from first tilt at or below 35 degrees (ms)');ax.legend()
    axs[0].set_ylabel('Trunk tilt (degrees)')
    fig.savefig(out/'tilt.png',dpi=160)
    n=read(ROOT/'project.json')['goal_execution']['getup_left_impact_observer_retry']
    p=ROOT/n['collection'];raw=read(p);sub=p.parent/'original-first'
    poses=[]
    for chunk in raw['branches']['original-first']['chunks']:
        source=sub/chunk['file'];assert sha(source)==chunk['sha256']
        with np.load(source) as z:poses.extend(z['qpos'][:,scenes])
    render_movie(p.parent,out/'recovery.mp4',scenes,[np.array(poses)[:,i] for i in range(4)],
                 [series[w] for w in scenes],['']*4)


def render_comparison(out,neck_limit=False,paired_outcomes=False):
    n=read(ROOT/'project.json')['goal_execution']['getup_neck_limit' if neck_limit else 'getup_tilt_knee']
    p=ROOT/n['collection'];raw=read(p);scenes=[404,404,531,531] if paired_outcomes else [297,297,677,677]
    roles=['original-first','neck-limit' if neck_limit else 'tilt-knee']*2
    poses=[];series=[]
    for role,w in zip(roles,scenes):
        points=[]
        for ch in raw['branches'][role]['chunks']:
            path=p.parent/role/ch['file'];assert sha(path)==ch['sha256']
            with np.load(path) as z:points.extend(z['qpos'][:,w])
        q=np.array(points);poses.append(q)
        tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
        series.append((np.arange(1,len(q)+1)*20,tilt))
    render_movie(p.parent,out/('paired-slow.mp4' if paired_outcomes else 'neck-slow.mp4' if neck_limit else 'knee-slow.mp4'),scenes,poses,series,roles)


def render_movie(folder,outvideo,scenes,poses,series,roles,samples=None):
    model=Scene(configured(read(folder/'protocol.json')).scene,device='cpu').compile()
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.55;cam.elevation=-15
    enc=imageio_ffmpeg.write_frames(str(outvideo),(640,416),fps=12.5,codec='libx264')
    enc.send(None)
    # Slow the first 1.4 seconds then sample every 200 ms to show the rest of the scoring horizon.
    if samples is None:
        samples=[*range(70),*range(79,450,10)]
    with mujoco.Renderer(model,height=170,width=300) as renderer:
        for k in samples:
            canvas=Image.new('RGB',(640,416),'#172834');dr=ImageDraw.Draw(canvas)
            for i,w in enumerate(scenes):
                data.qpos[:]=poses[i][k];mujoco.mj_forward(model,data)
                a,b,e,f=data.qpos[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*f+b*e),1-2*(e*e+f*f)))
                cam.lookat[:]=[data.qpos[0],data.qpos[1],.085]
                renderer.update_scene(data,camera=cam)
                x=(i%2)*320;y=(i//2)*208
                canvas.paste(Image.fromarray(renderer.render()),(x+10,y+22))
                t,ang=series[i]
                dr.text((x+9,y+5),f'{w} {roles[i]}  release +{t[k]} ms   tilt {ang[k]:.1f} deg',fill='white')
            enc.send(canvas.tobytes())
    enc.close()
    frames=imageio_ffmpeg.read_frames(str(outvideo))
    assert next(frames)['fps']==12.5 and sum(1 for _ in frames)==len(samples)

if __name__=='__main__':
    main()
