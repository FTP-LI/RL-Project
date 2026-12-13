"""Synchronize three separate input comparisons with native coordinates, clock and measured speeds."""
from pathlib import Path
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
from analyze_walk_speed_tracking import ROOT,OUT,RAW,NAMES,ROLES,sources,read,dump,digest,table
def main():
    plan,ledger=sources()
    role=ROLES[1];folder=RAW/role
    with np.load(folder/"entry/boundary.npz") as start:
        ids=[int(min(w for w in plan["seven_command"]["groups"][name] if start["eligible"][w])) for name in NAMES]
        assert start["eligible"][801] and 801 in plan["seven_command"]["groups"]["forward"]
        ids[0]=801
        poses=start["qpos"][ids]
    side="lateral-028" if (folder/"lateral-028/receipt.json").exists() else "lateral-022"
    tests=["forward-0135",side,side]
    data={};clipped={}
    for arm in ("original-a",*dict.fromkeys(tests)):
        rec=read(folder/arm/"receipt.json")
        samples=[]
        for t in range(1225,2126,100):
            p=folder/arm/f"trace-{t}.npz"
            assert digest(p)==rec["files"][p.name]
            with np.load(p) as z:samples.append((z["qpos"][:,ids],z["velocity"][:,ids]))
        q,v=map(np.concatenate,zip(*samples))
        v=np.stack([v[:,0,0],v[:,1,1],-v[:,2,1]],1)
        data[arm]=(np.concatenate([poses[None],q]),v)
    for j,arm in enumerate(tests):
        for k,a in enumerate(("original-a",arm)):
            q,v=data[a]
            clipped[f"q{j}{k}"]=q[:,j];clipped[f"v{j}{k}"]=v[:,j]
    np.savez_compressed(OUT/"walk-poses.npz",**clipped)
    render(plan,ids,tests,role,clipped)

def render(plan,ids,tests,role,clipped):
    scene=Scene(configured(plan).scene,device="cpu")
    m=scene.compile();d=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.distance=.58;cam.elevation=-14
    font=Path("/mnt/c/Windows/Fonts/msyh.ttc");cn=font.exists()
    def face(n):return ImageFont.truetype(str(font) if cn else "DejaVuSans.ttf",n)
    big,normal,small=face(23),face(17),face(15)
    heading=["前进","左平移","右平移"] if cn else ["Forward","Left","Right"]
    cols=["#80c2ff","#69e0bd"];bg="#102033"
    times=[0]+[n for n in range(1,1001) if n%4==0 or (n%2==0 and (n<=60 or 190<=n<=270))]
    video=OUT/"comparison.mp4"
    w,h=384,186
    encoder=imageio_ffmpeg.write_frames(str(video),(w*3,632),fps=12.5,codec="libx264",quality=8,macro_block_size=1);encoder.send(None)
    feeds=[]
    try:
        with mujoco.Renderer(m,width=w,height=h) as renderer:
            for t in times:
                im=Image.new("RGB",(w*3,632),bg);draw=ImageDraw.Draw(im)
                slow=0<t<=60 or 190<=t<=270
                label=("末段指令" if cn else "Command")+f"   {t*.02:05.2f} s    |    "+("0.5x" if slow else "1x")
                draw.text((14,7),label,font=big,fill="white")
                draw.text((w*3-16,10),"入口二     浅黄线为目标距离     彩色条为沿指令轴的累计距离" if cn else "Entry B   |   Line: target   |   Bar: along command",font=normal,fill="#ffda88",anchor="ra")
                for j,name in enumerate(heading):
                    x=j*w;target=[.15,.08,.08][j]
                    draw.text((x+14,46),f"{name}    #{ids[j]}    {target:.2f} m/s",font=big,fill="#eef4fb")
                    for k,a in enumerate(("original-a",tests[j])):
                        q,v=clipped[f"q{j}{k}"],clipped[f"v{j}{k}"]
                        y=82+k*254
                        z=q[t];d.qpos[:]=z;mujoco.mj_forward(m,d)
                        qw,qx,qy,qz=q[0,3:7]
                        yaw=np.degrees(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
                        cam.azimuth=yaw+(90 if j==0 else 180);cam.lookat[:]=(z[0],z[1],.11)
                        renderer.update_scene(d,camera=cam)
                        im.paste(Image.fromarray(renderer.render()),(x,y+25))
                        speed=float(v[max(0,t-50):t].mean()) if t else 0.
                        distance=float(v[:t].astype(float).sum()*.02)
                        feeds.append(dict(step=t,world=ids[j],arm=a,mean_speed=speed,distance=distance))
                        text=(("原控制甲" if cn else "Original") if k==0 else ("前进终值0.135" if j==0 else ("侧移幅值0.28" if a=="lateral-028" else "侧移幅值0.22")) if cn else tests[j])
                        draw.text((x+12,y),text,font=normal,fill=cols[k])
                        draw.text((x+w-14,y),f"{speed:.3f} m/s",font=normal,fill=cols[k],anchor="ra")
                        base=x+14;span=w-32;line=y+228
                        draw.rectangle([base,line,base+span,line+5],fill="#395069")
                        draw.rectangle([base,line,base+np.clip(distance/(target*21),0,1)*span,line+5],fill=cols[k])
                        top=base+span*t*.02/21
                        draw.line([(top,line-6),(top,line+11)],fill="#ffda88",width=3)
                draw.text((14,603),"速度取最近1秒均值，首秒按已走时间计算。三列为不同场景，每列上下共用同一初态。" if cn else "Trailing 1s speed. Same initial state within each column.",font=small,fill="#d4e5f5")
                if t==400:im.save(OUT/"walk.png")
                encoder.send(im.tobytes())
                if t%200==0:print("RENDER",t,flush=True)
    finally:encoder.close()
    reader=imageio_ffmpeg.read_frames(str(video));meta=next(reader)
    assert meta["fps"]==12.5 and sum(1 for _ in reader)==len(times)
    table(OUT/"walk-frames.csv",feeds)
    dump(OUT/"clip.json",dict(role=role,worlds=ids,commands=list(NAMES),candidates=tests,reference="original-a",seconds=20,frames=len(times),fps=12.5,steps=times,sha256=digest(video),
        pose_sha256=digest(OUT/"walk-poses.npz"),positions="native qpos after each 20 ms control interval, t=0 from the saved boundary"))
if __name__=="__main__":main()
