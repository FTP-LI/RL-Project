"""Render measured get-up loads and synchronized poses of two scenes in both physical repeats."""
import imageio_ffmpeg
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from render_getup_recovery_stages import plt
from kernel import apply_figure_style
from measure_getup_223_428_load_response import route, KEY, REPORT


def main():
    node=route.read(route.PROJECT)['goal_execution'][KEY]
    source=route.ROOT/node['collection']; col=route.read(source,node['collection_sha256'])
    file=source.parent/'getup-response.npz';assert route.sha(file)==col['entry_response_sha256']
    cfg=route.read(source.parent/'protocol.json',col['protocol_sha256'])
    model=Scene(configured(cfg).scene,device='cpu').compile()
    plant=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.48;cam.elevation=-12
    path=REPORT/'getup-load.mp4';times=np.arange(9,600,5)
    writer=imageio_ffmpeg.write_frames(str(path),(640,416),fps=15,codec='libx264');writer.send(None)
    apply_figure_style(sizes=(10,9,8))
    fig,axs=plt.subplots(2,2,figsize=(9,5),layout='constrained',sharex=True,sharey=True)
    try:
        with np.load(file) as z,mujoco.Renderer(model,height=144,width=304) as ren:
            role=z['role'];qs=z['qpos'];loads=z['load_bw']
            for i in range(2):
                for j,r in enumerate(route.ROLES):
                    ax=axs[i,j];y=loads[role==r,i]
                    for channel,name in [(1,'Head'),(2,'Left foot'),(3,'Right foot')]:
                        ax.plot(np.arange(2,1201,2),y[:,channel],label=name,lw=1)
                    ax.set_title(f'Scene {z["worlds"][i]}, repeat {j+1}')
                    if not j:ax.set_ylabel('Load / body weight')
                    if i:ax.set_xlabel('Time after release (ms)')
            axs[0,0].legend(frameon=False)
            for step in times:
                canvas=Image.new('RGB',(640,416),'#18252e');draw=ImageDraw.Draw(canvas)
                for i in range(2):
                    for j,r in enumerate(route.ROLES):
                        idx=np.flatnonzero(role==r)[step];q=qs[idx,i];l=loads[idx,i];x=j*320+8;y=i*208
                        plant.qpos[:]=q;mujoco.mj_forward(model,plant)
                        a,b,c,d=q[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:]=[q[0],q[1],.08];ren.update_scene(plant,camera=cam)
                        canvas.paste(Image.fromarray(ren.render()),(x,y+25))
                        draw.text((x,y+6),f'Scene {z["worlds"][i]}   Repeat {j+1}   {(step+1)*2} ms',fill='white')
                        draw.text((x,y+177),f'Load / weight: head {l[1]:.2f}   L {l[2]:.2f}   R {l[3]:.2f}',fill='white')
                writer.send(canvas.tobytes())
    finally:writer.close()
    fig.savefig(REPORT/'support.png',dpi=160);plt.close(fig)
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames);assert meta['fps']==15 and sum(1 for _ in frames)==len(times)
    route.write(REPORT/'video-check.json',dict(frames=len(times),fps=15,first_ms=20,last_ms=1200,sha256=route.sha(path)))


if __name__=='__main__':
    main()
