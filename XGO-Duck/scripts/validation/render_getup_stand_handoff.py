"""Render the last stable get-up and the next 50 standing actions at individual control frames."""
import json
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from check_getup_neck_target_handoff import ROOT,checked

def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_head_release_balance_physical']
    path=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(path.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],col['protocol_sha256']).read_bytes())
    roles=('aware-path-first','aware-path-repeat','support-before-lift')
    worlds=428;out=ROOT/'records/reports/getup-stand-handoff';out.mkdir(exist_ok=True)
    steps=np.r_[np.arange(501,541,5),np.arange(541,601)];fields=('qpos','angular_velocity','foot_contact','head_contact','mode','roll_phase')
    data=[]
    for role in roles:
        br=col['branches'][role]
        piece=next(p for p in br['chunks'] if p['first']==501 and p['last']==600)
        with np.load(checked(path.parent/role/piece['file'],piece['sha256'])) as z:data.append({k:z[k][:,worlds] for k in fields})
    model=Scene(configured(cfg).scene,device='cpu').compile();sim=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.49;cam.elevation=-12
    a,b,c,d=data[0]['qpos'][49,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
    video=out/'428-stand-handoff.mp4';writer=imageio_ffmpeg.write_frames(str(video),(960,238),fps=8,codec='libx264');writer.send(None)
    try:
        with mujoco.Renderer(model,width=304,height=144) as render:
            for step in steps:
                t=step-501;frame=Image.new('RGB',(960,238),'#14252d');draw=ImageDraw.Draw(frame)
                for i,m in enumerate(data):
                    x=i*320+8;q=m['qpos'][t];sim.qpos[:]=q;mujoco.mj_forward(model,sim)
                    cam.lookat[:]=[q[0],q[1],.085];render.update_scene(sim,camera=cam);frame.paste(Image.fromarray(render.render()),(x,25))
                    label=('Collision-aware 1','Collision-aware 2','Support before lift')[i]
                    draw.text((x,5),f'{label}  |  Scene 428',fill='white')
                    tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                    feet=m['foot_contact'][t];head=m['head_contact'][t];speed=np.linalg.norm(m['angular_velocity'][t])
                    draw.text((x,174),f'State {step}   {(step-550)*20:+d} ms   Mode {int(m["mode"][t])}',fill='white')
                    draw.text((x,193),f'Height {q[2]*1000:.1f} mm   Tilt {tilt:.1f} deg   Spin {speed:.2f} rad/s',fill='white')
                    draw.text((x,212),f'Head {int(head)}    Left foot {int(feet[0])}    Right foot {int(feet[1])}',fill='white')
                writer.send(frame.tobytes())
    finally:writer.close()
    read=imageio_ffmpeg.read_frames(str(video));meta=next(read);assert sum(1 for _ in read)==len(steps) and meta['fps']==8
    import hashlib
    (out/'video-check.json').write_text(json.dumps(dict(world=428,roles=roles,frames=len(steps),fps=8,
        focus_first=541,focus_last=600,sha256=hashlib.sha256(video.read_bytes()).hexdigest()),indent=2))
    print(len(steps),video,flush=True)

if __name__=='__main__':main()
