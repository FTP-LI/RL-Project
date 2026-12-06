"""Show the actual neck response, head contact and full landing of scene 777 on one clock."""
import csv
import numpy as np
import imageio_ffmpeg
import mujoco
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from render_getup_recovery_stages import plt
from review_roll_landing_net_progress import read_window
from test_roll_neck_pulse_timing import KEY,REPORT,ROLES,dev


def main():
    n=dev.read(dev.PROJECT)['goal_execution'][KEY];src=dev.ROOT/n['collection'];raw=dev.read(src,n['collection_sha256'])
    folder=src.parent;p=dev.read(folder/'protocol.json');model=Scene(configured(p).scene,device='cpu').compile()
    plant=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.53;cam.elevation=-13
    joint=raw['qpos_joint_addresses'][p['walking']['joint_names'].index('neck_pitch')]
    states=[]
    for role in ROLES:
        trace=read_window(folder,dict(prefix=raw['prefix'],role=role,branch=raw['branches'][role]),
                          [777],600,1125,('qpos','ground_contact','head_contact','roll_phase'))
        if states:
            for k in trace:trace[k][0]=states[0][k][0]
        states.append(trace)
    times=np.r_[np.arange(0,21,2),np.repeat(np.arange(21,36),3),np.arange(36,90),np.arange(90,251,3),np.arange(260,526,10),525]
    path=REPORT/'scene777.mp4'
    writer=imageio_ffmpeg.write_frames(str(path),(960,240),fps=15,codec='libx264')
    writer.send(None)
    try:
        with mujoco.Renderer(model,height=168,width=302) as renderer:
            for step in times:
                canvas=Image.new('RGB',(960,240),'#13222b');draw=ImageDraw.Draw(canvas)
                for col,(s,label) in enumerate(zip(states,['Control 1 (540 ms)','Control 2 (540 ms)','Candidate (500 ms)'])):
                    q=s['qpos'][step,0];plant.qpos[:]=q;mujoco.mj_forward(model,plant)
                    a,b,c,d=q[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                    cam.lookat[:]=[q[0],q[1],.085];renderer.update_scene(plant,camera=cam)
                    x=col*320+8;canvas.paste(Image.fromarray(renderer.render()),(x,30))
                    t=step*20;start=(500 if col==2 else 540)
                    draw.text((x,8),f'{label}   T+{t} ms',fill='white')
                    draw.text((x,201),f"Neck {q[joint]:+.3f} rad   Pulse {'ON' if start<=t<start+100 else 'off'}",fill='white')
                    draw.text((x,219),f"Head {int(s['head_contact'][step,0])}    Ground {int(s['ground_contact'][step,0])}",fill='white')
                writer.send(canvas.tobytes())
    finally:writer.close()
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames);assert meta['fps']==15 and sum(1 for _ in frames)==len(times)
    with (REPORT/'response.csv').open() as f:rows=list(csv.DictReader(f))
    from kernel import apply_figure_style
    apply_figure_style(sizes=(10,9,8))
    fig,axs=plt.subplots(2,1,figsize=(7,4.4),layout='constrained',sharex=True)
    for role,label,style in zip(ROLES,['Control 1','Control 2','40 ms earlier'],['-','--','-.']):
        r=[v for v in rows if v['role']==role];ts=[int(v['ms']) for v in r]
        for ax,key in zip(axs,['mean_neck_rad','head_contact']):
            ax.plot(ts,[float(v[key]) for v in r],style,label=label,lw=1.5)
    for ax in axs:
        for x in [500,540,600,640]:ax.axvline(x,ls=':',lw=.6,color='0.6')
    axs[0].set_ylabel('Mean neck angle (rad)');axs[0].legend(frameon=False,ncol=3)
    axs[1].set_ylabel('Scenes with head contact');axs[1].set_xlabel('Time after roll request (ms)')
    fig.savefig(REPORT/'timing-response.png',dpi=170);plt.close(fig)
    dev.write(REPORT/'video-check.json',dict(world=777,frames=len(times),fps=15,simulated_interval_ms=[0,10500],
        sha256=dev.sha(path),columns=list(ROLES),angle_is_measured=True))
    print('Verified synchronized frames',len(times))

if __name__=='__main__':main()
