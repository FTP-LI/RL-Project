"""Replay scene 428 with measured contact loads and show the loss of both foot contacts."""
import csv
import numpy as np
import imageio_ffmpeg
import mujoco
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from render_getup_recovery_stages import plt
from kernel import apply_figure_style
from measure_getup_pivot_pressure_response import route,KEY,REPORT


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    src=route.ROOT/node['collection'];raw=route.read(src,node['collection_sha256'])
    source=src.parent/'pivot-pressure.npz';assert route.sha(source)==raw['entry_response_sha256']
    with (REPORT/'pressure-by-control.csv').open() as f:records=list(csv.DictReader(f))
    model=Scene(configured(route.read(src.parent/'protocol.json')).scene,device='cpu').compile()
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.48;cam.elevation=-13
    apply_figure_style(sizes=(10,9,8));fig,axes=plt.subplots(2,2,figsize=(8,4.6),sharex=True,layout='constrained')
    times=list(range(175,326));path=REPORT/'scene428-pressure.mp4'
    writer=imageio_ffmpeg.write_frames(str(path),(640,224),fps=15,codec='libx264');writer.send(None)
    try:
        with np.load(source) as z,mujoco.Renderer(model,height=144,width=304) as ren:
            groups=[]
            for j,role in enumerate(route.ROLES):
                rows=[r for r in records if r['role']==role and r['world']=='428']
                assert [int(r['control']) for r in rows]==times
                active=z['role']==role;controls=z['control'][active];poses=z['qpos'][active,1]
                indices=[np.flatnonzero(controls==k)[-1] for k in times]
                groups.append((rows,poses[indices]))
                axes[0,j].set_title(f'Repeat {j+1}')
                for key,label in [('head_bw','Head'),('left_bw','Left foot'),('right_bw','Right foot')]:
                    axes[0,j].plot(times,[float(r[key]) for r in rows],label=label,lw=1.1)
                axes[1,j].plot(times,[float(r['feet_fore_mm']) if r['feet_fore_mm'] else np.nan for r in rows],lw=1.2)
                axes[1,j].axhline(0,color='.6',lw=.7);axes[1,j].set_xlabel('Control step')
                for ax in axes[:,j]:
                    for k in (207,244,275):ax.axvline(k,color='.6',ls=':',lw=.7)
            axes[0,0].set_ylabel('Load / body weight');axes[0,0].legend(frameon=False)
            axes[1,0].set_ylabel('Feet CoP ahead of COM (mm)')
            for i,k in enumerate(times):
                canvas=Image.new('RGB',(640,224),'#172832');draw=ImageDraw.Draw(canvas)
                for j,(rows,poses) in enumerate(groups):
                    x=8+j*320;r=rows[i];q=poses[i];data.qpos[:]=q;mujoco.mj_forward(model,data)
                    a,b,c,d=q[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                    cam.lookat[:]=[q[0],q[1],.085];ren.update_scene(data,camera=cam)
                    canvas.paste(Image.fromarray(ren.render()),(x,26))
                    draw.text((x,6),f'Scene 428   Repeat {j+1}   Step {k}',fill='white')
                    draw.text((x,177),f'Head {float(r["head_bw"]):.2f}   Left {float(r["left_bw"]):.2f}   Right {float(r["right_bw"]):.2f}  BW',fill='white')
                    cop=f'{float(r["feet_fore_mm"]):+.1f} mm' if r['feet_fore_mm'] else 'unloaded'
                    draw.text((x,196),'Feet pressure center vs COM: '+cop,fill='white')
                writer.send(canvas.tobytes())
    finally:writer.close()
    fig.savefig(REPORT/'pressure.png',dpi=160);plt.close(fig)
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames);assert sum(1 for _ in frames)==151 and meta['fps']==15
    route.write(REPORT/'video-check.json',dict(frames=151,fps=15,first_control=175,last_control=325,sha256=route.sha(path)))


if __name__=='__main__':main()
