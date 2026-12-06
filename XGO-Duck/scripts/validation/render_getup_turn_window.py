"""Render paired native poses aligned by trunk inclination, and plot their measured speed."""
import argparse
import csv
from pathlib import Path
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mjlab.scene import Scene
from analyze_getup_release_turn import ROOT,read,sha
from preflight_nominal_timestep_low_friction import configured


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    out=args.out
    with (out/'traces.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (out/'crossings.csv').open() as f:
        crossings=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained',sharey=True)
    scenes=[297,798,677,344]
    for i,w in enumerate(scenes):
        ax=axes[i//2]
        for role in ('original-first','original-repeat'):
            rr=[r for r in crossings if r['role']==role and int(r['scene'])==w]
            x=[int(r['gate']) for r in rr];y=[float(r['speed_deg_s']) for r in rr]
            ax.plot(x,y,linestyle='-' if role=='original-first' else ':',color=('tab:blue','tab:orange')[i%2],
                    marker='.' if role=='original-first' else None,label=str(w) if role=='original-first' else None)
    for ax in axes:
        ax.invert_xaxis();ax.set_xlabel('Trunk tilt at first crossing (degrees)');ax.legend()
    axes[0].set_ylabel('Closing speed over preceding 20 ms (deg/s)')
    fig.savefig(out/'speed.png',dpi=160)
    node=read(ROOT/'project.json')['goal_execution']['getup_turn_window_probe']
    folder=(ROOT/node['collection']).parent
    raw=read(folder/'collection.json')
    src=folder/'original-first/native-load-torque.npz'
    assert sha(src)==raw['branches']['original-first']['native_sha256']
    with np.load(src) as z:
        qpos=z['sample_qpos'];ids=list(z['worlds'])
    model=Scene(configured(read(folder/'protocol.json')).scene,device='cpu').compile()
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.54;cam.elevation=-15
    enc=imageio_ffmpeg.write_frames(str(out/'angle-aligned.mp4'),(640,448),fps=10,codec='libx264')
    enc.send(None)
    traces=[[r for r in rows if r['role']=='original-first' and int(r['scene'])==w] for w in scenes]
    with mujoco.Renderer(model,height=166,width=300) as renderer:
        for gate in range(85,34,-1):
            canvas=Image.new('RGB',(640,448),'#172834');dr=ImageDraw.Draw(canvas)
            for i,w in enumerate(scenes):
                r=next(x for x in traces[i] if float(x['tilt'])<=gate)
                ms=int(r['ms']);data.qpos[:]=qpos[ms//2-1,ids.index(w)]
                mujoco.mj_forward(model,data)
                a,b,e,f=data.qpos[3:7]
                cam.azimuth=90+np.degrees(np.arctan2(2*(a*f+b*e),1-2*(e*e+f*f)))
                cam.lookat[:]=[data.qpos[0],data.qpos[1],.085]
                renderer.update_scene(data,camera=cam)
                x=(i%2)*320;y=(i//2)*224
                canvas.paste(Image.fromarray(renderer.render()),(x+10,y+22))
                dr.text((x+9,y+5),f'{w}  |  {gate} deg  |  release +{ms} ms',fill='white')
                dr.text((x+9,y+190),f"Closing speed {float(r['speed']):.0f} deg/s",fill='white')
                dr.text((x+9,y+206),f"Head {float(r['head_moment']):+.3f} Nm   Left {float(r['left_moment']):+.3f} Nm",fill='#ffde8c')
            enc.send(canvas.tobytes())
    enc.close()
    frames=imageio_ffmpeg.read_frames(str(out/'angle-aligned.mp4'))
    assert next(frames)['fps']==10 and sum(1 for _ in frames)==51

if __name__=='__main__':
    main()
