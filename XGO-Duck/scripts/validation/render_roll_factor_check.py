"""Show a single measured case under six simulated conditions."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-factor-check'

def read(p):return list(csv.DictReader(p.open()))
def main():
    arms=['original-a','original-b','left','right','supply','floor']
    labels=['Control A','Control B','Left +0.08 m/s','Right -0.08 m/s','Supply 7.4 V','Friction 1.0']
    rows=read(OUT/'example.csv')
    lookup={(r['arm'],int(r['k'])):r for r in rows}
    w=int(rows[0]['world'])
    stats=read(OUT/'curves.csv')
    apply_figure_style(sizes=(11,10,9))
    fig,ax=plt.subplots(2,2,figsize=(11,6.7),layout='constrained')
    for arm,name,color,style in zip(arms,labels,['#1d3557','#8b9bab','#bc4821','#00775c','#8f478b','#946909'],['-','--','-.','-','--','-.']):
        series=[x for x in stats if x['arm']==arm]
        for field,a,title,lo,hi in [('vin_med',ax[0,0],'Median supply (V)',609,665),('both',ax[0,1],'Both feet in contact (count)',633,670),('angle',ax[1,0],'Angle complete (count)',646,710),('hold',ax[1,1],'Stable landing (count)',745,815)]:
            pts=[x for x in series if lo<=int(x['k'])<=hi]
            a.plot([int(x['k']) for x in pts],[float(x[field]) for x in pts],c=color,ls=style,lw=1.5,label=name)
            a.set_ylabel(title)
            a.set_xlabel('Step')
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=3)
    fig.savefig(OUT/'response.png',dpi=120);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-12
    z=np.load(OUT/'example.npz')

    dest=OUT/'factors.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1008,544),fps=10,codec='libx264')
    writer.send(None)
    end=min(len(z[a])+608 for a in arms)
    steps=sorted({k for k in [*range(609,675),*range(675,815,4),end] if k<=end})
    b,c,d,e=z[arms[0]][0,3:7]
    cam.azimuth=65+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
    try:
        with mujoco.Renderer(m,width=320,height=202) as render:
            for k in steps:
                frame=Image.new('RGB',(1008,544),'#132235');draw=ImageDraw.Draw(frame)
                for j,(arm,label) in enumerate(zip(arms,labels)):
                    q=z[arm][k-609].copy();q[:2]=0
                    data.qpos[:]=q;mujoco.mj_forward(m,data)
                    cam.lookat[:]=(0,0,.095)
                    render.update_scene(data,camera=cam)
                    render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                    x=8+(j%3)*336;y=(j//3)*272
                    draw.text((x,y+6),f'{label} | Case {w} | Step {k}',fill='white')
                    frame.paste(Image.fromarray(render.render()),(x,y+26))
                    row=lookup[arm,k]
                    draw.text((x,y+233),'Contacts L/R '+row['left']+'/'+row['right']+'   Supply %.2f V'%float(row['vin']),fill='#ffdc87')
                    draw.text((x,y+251),'Angle '+('OK' if row['angle']=='1' else 'pending')+'   |   Best hold '+row['best']+' / 100',fill='white')
                if k in (625,646,end):frame.save(OUT/f'step-{k}.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(1008,544) and sum(1 for f in reader)==len(steps)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=10,steps=steps,world=w,arms=arms)))
    print(len(steps),'decoded frames')
if __name__=='__main__':main()
