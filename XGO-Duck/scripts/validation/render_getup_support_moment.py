"""Annotate measured head/left support locations and torque on the paired 2ms replay."""
import numpy as np
import imageio.v2 as imageio
import mujoco
from mjlab.scene import Scene
from PIL import Image,ImageDraw,ImageFont
from plot_forward_support_continuation import find_font
from run_getup_release_turn import base
from analyze_getup_support_moment import OUT,ROOT,read,sha

def main(key='getup_support_moment',out=OUT,neck=False):
    node=read(ROOT/'project.json')['goal_execution'][key]
    folder=(ROOT/node['collection']).parent;raw=read(folder/'collection.json')
    roles=read(folder/'protocol.json')['standing_pair']['roles']
    stem='neck-order' if neck else 'support-moment'
    series=read(out/'formal-series.json') if neck else None
    if neck:
        chunk=raw['prefix']['chunks'][-1];prefix=folder/'shared'/chunk['file']
        assert sha(prefix)==chunk['sha256'] and chunk['last']==100
        with np.load(prefix) as z:release_qpos=z['qpos'][-1]
    arrays=[]
    for role in roles:
        sub=folder/role;b=raw['branches'][role]
        assert sha(sub/'solved-wrench.npz')==b['wrench_sha256'] and sha(sub/'native-load-torque.npz')==b['native_sha256']
        with np.load(sub/'solved-wrench.npz') as z:
            c=z['contacts'];com=z['com'];ids=list(z['worlds']);rot=z['rot']
        with np.load(sub/'native-load-torque.npz') as z:
            ix=[list(z['worlds']).index(w) for w in ids];q=z['sample_qpos'][(z['control']>=100)&(z['control']<113)][:,ix]
        arrays.append((ids,c,com,q,rot))
    model=Scene(base.release.base.configured(read(folder/'protocol.json')).scene,device='cpu').compile()
    if neck:
        idx=read(folder/'protocol.json')['walking']['joint_names'].index('neck_pitch')
        joint=model.joint('robot/neck_pitch')
        assert joint.qposadr[0]==raw['qpos_joint_addresses'][idx] and joint.dofadr[0]==joint.qposadr[0]-1
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-13
    font=ImageFont.truetype(str(find_font()),16)
    W,H=278,148;tile=225
    with mujoco.Renderer(model,height=H,width=W) as renderer,imageio.get_writer(out/(stem+'.mp4'),fps=10 if neck else 20,codec='libx264',macro_block_size=1) as movie:
        if neck:
            intro=Image.new('RGB',(4*W,2*tile+44),'white');draw=ImageDraw.Draw(intro)
            for y,line in enumerate(['释放：0ms　开始发第100步指令','上行：297与成功例798　下行：677与成功例344',
                                     '列序：原控制一、原控制二、候选、原控制一的成功参照',
                                     '先看颈部实际转速，再看左脚力矩。负力矩使机身向外倾倒。',
                                     '在60ms发新指令，62ms是这条指令后第一帧2ms物理采样。']):
                draw.text((26,90+46*y),line,font=font,fill='#183b47')
            for _ in range(10):movie.append_data(np.asarray(intro))
        for k in (range(104) if neck else [*range(5,30),*range(35,75),*range(85,110)]):
            frame=Image.new('RGB',(4*W,2*tile+44),'white');d=ImageDraw.Draw(frame)
            for col,(arm,worlds,title) in enumerate([(0,(297,677),'原控制一'),(1,(297,677),'原控制二'),(2,(297,677),'颈俯仰候选' if neck else '头俯仰候选'),(0,(798,344),'成功参照')]):
                ids,c,com,q,rot=arrays[arm];axis0=rot[k,:,:,2]
                for row,w in enumerate(worlds):
                    i=ids.index(w);x0=col*W;y0=row*tile
                    # Contact geometry was assembled at the beginning of this 2ms solve.
                    data.qpos[:]=release_qpos[w] if neck and k==0 else q[k-1,i];mujoco.mj_forward(model,data)
                    a,b,e,f=data.qpos[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*f+b*e),1-2*(e*e+f*f)))
                    cam.lookat[:]=data.qpos[:3];renderer.update_scene(data,camera=cam)
                    frame.paste(Image.fromarray(renderer.render()),(x0,y0+22))
                    cams=renderer.scene.camera;eye=(cams[0].pos+cams[1].pos)/2;fw=cams[0].forward;up=cams[0].up;right=np.cross(fw,up)
                    scale=H*cams[0].frustum_near/(cams[0].frustum_top-cams[0].frustum_bottom)
                    def dot(pt,color):
                        rel=pt-eye;z=rel@fw
                        x=x0+W/2+scale*(rel@right)/z;y=y0+22+H/2-scale*(rel@up)/z
                        if x0<x<x0+W and y0+22<y<y0+H+22:d.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='black')
                    dot(com[k,i],'yellow');axis=np.cross(axis0[i],[0.,0.,1.]);axis/=np.linalg.norm(axis)
                    for line,(g,name,color) in enumerate([(1,'头','orange'),(2,'左脚','cyan')]):
                        contacts=c[k,i];v=contacts[(contacts[:,0]==g)&(contacts[:,6]>0)]
                        force=v[:,6].sum();moment=0.
                        if len(v):
                            dot(np.average(v[:,1:4],axis=0,weights=v[:,6]),color)
                            moment=(np.cross(v[:,1:4]-com[k,i],v[:,4:7])+v[:,7:]).sum(0)@axis
                        if not neck or g==2:
                            d.text((x0+3,y0+172+21*line),f'{name}：{force:.2f} N　{moment:+.3f} N·m',font=font,fill='#183b47')
                    if neck:
                        pair_id=('297','677')[row]
                        # The top row continues on the shared clock beyond the 140ms diagnostic endpoint.
                        values=series[roles[arm]][pair_id]
                        if k<len(values):
                            sample=values[k];j=int(col==3)
                            note=f"颈目标{sample['target'][j]:+.2f} rad　转速{sample['speed'][j]:+.2f} rad/s"
                        else:note='已过297的140ms观察终点'
                        d.text((x0+3,y0+172),note,font=font,fill='#183b47')
                    d.text((x0+3,y0+1),f'{title} · {w}',font=font,fill='black')
            ms=2*k+2
            d.text((6,2*tile+7),f'释放后{ms}ms　{50 if neck else 25}倍慢放　黄：整机质心　橙：头部受力中心　青：左脚受力中心　正力矩朝向直立',font=font,fill='black')
            movie.append_data(np.asarray(frame))
            if ms==(84 if neck else 140):frame.save(out/(stem+'.jpg'))
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['neck']:
        from analyze_getup_neck_order import KEY,OUT as neck_out
        main(KEY,neck_out,True)
    else:main()

