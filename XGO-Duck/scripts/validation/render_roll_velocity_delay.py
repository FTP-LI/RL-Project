"""Plot actual policy inputs and replay observed poses only."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-velocity-delay'

def read(p):return list(csv.DictReader(p.open()))
def main():
    arms=['baseline-a','baseline-b','extra']
    labels=['20 ms A','20 ms B','40 ms']
    trace=read(OUT/'timing.csv'); packets=read(OUT/'packets.csv')
    role='selected-first'
    fig,ax=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
    lookup={}
    for arm,name,color,style in zip(arms,labels,['#19436c','#b95818','#007457'],['-','--','-.']):
        times=[x for x in trace if x['role']==role and x['arm']==arm]
        signal=[x for x in packets if x['role']==role and x['arm']==arm]
        for field,a,title,end in [('v196_sent',ax[0,0],'196 | Left hip rate input (rad/s)',645),('peak_depth_mm',ax[0,1],'Max head penetration (mm)',700),('feet',ax[1,0],'Both feet in contact (count)',750),('angle_ok',ax[1,1],'Angle complete (count)',750)]:
            samples=[x for x in (signal if field=='v196_sent' else times) if int(x['k'])<=end and (field!='v196_sent' or x['active196']=='1')]
            a.plot([int(x['k']) for x in samples],[float(x[field]) for x in samples],c=color,ls=style,lw=1.6,label=name)
            a.set_ylabel(title)
            a.set_xlabel('Step')
    ax[0,1].axhline(5,lw=1,ls=':',color='gray')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3)
    fig.savefig(OUT/'signals.png',dpi=120);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-12
    z=np.load(OUT/'views.npz')

    dest=OUT/'delay.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1008,512),fps=9,codec='libx264')
    writer.send(None)
    end=min(735,min(len(z[role+'_'+arm])+600 for arm in arms))
    steps=sorted(set([*range(601,min(670,end+1)),*range(670,end,3),end]))
    try:
        with mujoco.Renderer(m,width=320,height=197) as render:
            for k in steps:
                frame=Image.new('RGB',(1008,512),'#132235');draw=ImageDraw.Draw(frame)
                for i,w in enumerate((77,196)):
                    b,c,d,e=z[role+'_baseline-a'][0,i,3:7]
                    cam.azimuth=70+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                    for j,(a,label) in enumerate(zip(arms,labels)):
                        q=z[role+'_'+a][k-601,i].copy();q[:2]=0
                        data.qpos[:]=q;mujoco.mj_forward(m,data)
                        cam.lookat[:]=(0,0,.095)
                        render.update_scene(data,camera=cam)
                        render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        x=8+j*336;y=i*256
                        draw.text((x,y+6),f'{label}  |  Case {w}  |  Step {k}',fill='white')
                        frame.paste(Image.fromarray(render.render()),(x,y+26))
                        tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                        draw.text((x,y+230),'Tilt %.1f deg   |   Body height %.1f mm'%(tilt,q[2]*1000),fill='#ffdc87')
                if k in (625,646,end):frame.save(OUT/f'step-{k}.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(1008,512) and sum(1 for f in reader)==len(steps)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=9,steps=steps,worlds=[77,196],arms=arms)))
    print(len(steps),'decoded frames')
if __name__=='__main__':main()
