"""Render recorded states. Also align by each run's own first loss of foot contact."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-neck-support-step'

def read(p):return list(csv.DictReader(p.open()))
def main():
    apply_figure_style(sizes=(11,10,9))
    arms=['control-a','control-b','pulse']
    labels=['Control A','Control B','Neck +0.02 rad']
    colors=['#234766','#bc571c','#017760']
    signals=read(OUT/'cases.csv')
    traces=read(OUT/'timing.csv')
    lookup={(s['arm'],int(s['world']),int(s['k'])):s for s in signals if s['role']=='selected-first'}
    fig,axis=plt.subplots(2,2,figsize=(11,6),layout='constrained')
    for col,role in enumerate(('selected-first','selected-repeat')):
        for i,(field,title) in enumerate(zip(('off','cumulative'),('No ground contact (count)','Missed forward angle (deg)'))):
            ax=axis[i,col]
            for a,color,label,style in zip(arms,colors,labels,['-','--','-.']):
                values=[float(row[field]) for row in traces if row['arm']==a and row['role']==role][:22]
                ax.plot(range(625,647),values,label=label,c=color,ls=style,lw=1.7)
            ax.set_ylabel(title)
            if i==0:ax.set_title(['First entry','Second entry'][col])
            if i==1:ax.set_xlabel('State step')
            ax.set_xticks([625,629,633,637,641,646])
    fig.legend(*axis[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3)
    fig.savefig(OUT/'lost.png',dpi=145);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-12
    z=np.load(OUT/'poses.npz')
    poses=z['selected-first'];ids=z['selected-first_ids'].tolist()
    dest=OUT/'support.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1008,640),fps=8,codec='libx264')
    writer.send(None)
    steps=list(range(624,671))
    try:
        with mujoco.Renderer(m,width=320,height=208) as render:
            for k in steps:
                frame=Image.new('RGB',(1008,640),'#132235');draw=ImageDraw.Draw(frame)
                for i,w in enumerate((175,236)):
                    b,c,d,e=poses[0,0,ids.index(w),3:7]
                    cam.azimuth=85+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                    for j,(a,label) in enumerate(zip(arms,labels)):
                        row=lookup[a,w,k]
                        q=poses[j,k-624,ids.index(w)].copy();q[:2]=0
                        data.qpos[:]=q;mujoco.mj_forward(m,data)
                        cam.lookat[:]=(0,0,.095)
                        render.update_scene(data,camera=cam)
                        render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        x=8+j*336;y=i*320
                        draw.text((x,y+8),f'{label}   |   case {w}   |   state {k}',fill='white')
                        frame.paste(Image.fromarray(render.render()),(x,y+35))
                        draw.text((x,y+251),'Ground '+('ON' if row['contact']=='1' else 'OFF')+'    |   Head '+('ON' if row['head']=='1' else 'OFF'),fill='#ffdc87')
                        draw.text((x,y+275),'Supported %.2f deg'%float(row['supported']),fill='white')
                        draw.text((x,y+295),'Peak since k624 %.2f / 330 deg'%float(row['peak_so_far']),fill='white')
                if k in (625,643,660):frame.save(OUT/f'step-{k}.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(1008,640) and sum(1 for f in reader)==len(steps)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=8,steps=steps,worlds=[175,236])))
    print(len(steps),'decoded frames')
if __name__=='__main__':main()
