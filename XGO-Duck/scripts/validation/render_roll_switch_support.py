"""Replay the same state before applying the timed or contact-based handoff."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-switch-support'

def read(p):return list(csv.DictReader(p.open()))
def main():
    arms=['timer-a','timer-b','event']
    labels=['Timer A','Timer B','Landing condition']
    ids=[782,196,750]
    data=read(OUT/'support.csv')
    lookup={(r['arm'],int(r['world']),int(r['k'])):r for r in data}
    apply_figure_style(sizes=(11,10,9))
    fig,ax=plt.subplots(3,3,figsize=(12,8),layout='constrained')
    for i,w in enumerate(ids):
        for j,(field,title) in enumerate([('left_bw','Left load / weight'),('right_bw','Right load / weight'),('dwell','Stable steps before transition')]):
            a=ax[i,j]
            for arm,l,color,style in zip(arms,labels,['#19436c','#c46426','#007457'],['-','--','-.']):
                ks=list(range(686,706 if j!=2 else 816))
                v=[float(lookup[arm,w,k][field]) for k in ks]
                if j==2:v=np.maximum.accumulate(v)
                a.plot(ks,v,label=l,c=color,ls=style,lw=1.5)
            a.set_ylim(bottom=0)
            if i==0:a.set_title(title)
            if j==0:a.set_ylabel('Case '+str(w))
            if i==2:a.set_xlabel('Step')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3)
    fig.savefig(OUT/'loads.png',dpi=118);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-12
    z=np.load(OUT/'poses.npz')

    dest=OUT/'support.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1008,816),fps=10,codec='libx264')
    writer.send(None)
    steps=[*range(660,680,3),*range(680,711),*range(711,815,3),815]
    try:
        with mujoco.Renderer(m,width=320,height=205) as render:
            for k in steps:
                frame=Image.new('RGB',(1008,816),'#132235');draw=ImageDraw.Draw(frame)
                for i,w in enumerate(ids):
                    b,c,d,e=z['prefix'][-1,i,3:7]
                    cam.azimuth=43+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                    for j,(a,label) in enumerate(zip(arms,labels)):
                        row=lookup[a,w,k]
                        q=(z[a][k-685,i] if k>685 else z['prefix'][k-660,i]).copy();q[:2]=0
                        data.qpos[:]=q;mujoco.mj_forward(m,data)
                        cam.lookat[:]=(0,0,.095)
                        render.update_scene(data,camera=cam)
                        render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        x=8+j*336;y=i*272
                        draw.text((x,y+6),f'{label} | Case {w} | Step {k}',fill='white')
                        frame.paste(Image.fromarray(render.render()),(x,y+26))
                        draw.text((x,y+235),'Contacts L/R '+row['left']+'/'+row['right']+'   Tilt %.1f deg'%float(row['tilt']),fill='#ffdc87')
                        txt='Shared approach' if k<=685 else 'Best hold %d / 100'%max(int(lookup[a,w,r]['dwell']) for r in range(686,k+1))
                        draw.text((x,y+253),txt,fill='white')
                if k in (685,690,795,815):frame.save(OUT/f'step-{k}.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(1008,816) and sum(1 for f in reader)==len(steps)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=10,steps=steps,worlds=ids,arms=arms)))
    print(len(steps),'decoded frames')
if __name__=='__main__':main()
