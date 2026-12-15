"""Animate the recorded active contacts only. No interpolated forces or latent poses."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import imageio_ffmpeg as fm
out=Path(__file__).resolve().parents[2]/'records/reports/rise-head-onset-677'
old=out.parent/'rise-knee-brake-probe'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def get(f,h):
    assert sha(f)==h
    with np.load(f) as d:return dict(d)
x,y=[get(out/(key+'.npz'),read(out/'results.json')['arms'][key]['sha256']) for key in ['ankle-a','ankle-b']]
z=get(old/'439.npz',read(old/'receipt.json')['traces']['439'])
color={1:'#ffd581',2:'#45d9c5',3:'#90aef7'}
fonts={i:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',i) for i in (17,19,21,25,28)}
def drawpage(chapter,t):
    frame=Image.new('RGB',(1152,720),'#0c1d2e');d=ImageDraw.Draw(frame)
    def label(x,y,s,size=19,ink='#eff6ff'):d.text((x,y),s,font=fonts[size],fill=ink)
    first=chapter==677
    label(30,15,'677号　固定同一套指令' if first else '439号　仅改变一次右膝下调量',28)
    label(830,20,f'第{(347 if first else 367)+t//5}步 · 求解{1+t%5}/5',21)
    label(30,64,'从发令起算，每个画面对应一次4ms求解。圆面积随法向力增加，交叉线为全身质心投影。',19,'#b8cad9')
    for i in range(2):
        X=24+564*i;O=X+251;P=378
        d.rounded_rectangle((X,114,X+540,640),14,fill='#132c40')
        label(X+20,127,(['固定指令甲','固定指令乙'] if first else ['右膝原样甲','下调减半甲'])[i],21)
        if first:
            r=(x,y)[i];c=r['contacts'][t];com=r['com'][t];rate=r['trace'][t,87]
        else:
            c=z['contacts'][i,t];com=z['com'][i,t];rate=z['sub'][i,t,40]
        total=np.zeros(4)
        for j in range(-4,5):
            fill='#637d8d' if not j else '#203e50'
            d.line((O+j*46,P-195,O+j*46,P+195),fill,width=1)
            d.line((O-195,P+j*46,O+195,P+j*46),fill,width=1)
        pts=[]
        for row in c:
            group=int(row[0])
            if group not in color or row[6]<=0:continue
            total[group]+=row[6]
            dx,dy=(row[1:3]-com[:2])*2300
            pts.append((float(row[6]),O+dx,P-dy,group))
        for f,a,b,g in sorted(pts,reverse=True):
            radius=f**.5*13
            d.ellipse((a-radius,b-radius,a+radius,b+radius),fill=color[g],outline='#0c1d2e',width=1)
        for k,name in enumerate(['头部','左脚','右脚'],1):
            label(X+18+175*(k-1),590,f'{name} {total[k]:.3f}N',19,color[k])
        label(X+330,130,f'左脚{sum(r[-1]==2 for r in pts)}个受力点',19,color[2])
    label(33,660,f'{(t+1)*4:>3}ms',25)
    label(353,664,'网格间距20mm　·　水平俯视　·　世界X轴向右，Y轴向上',19,'#b8cad9')
    return frame
def repeat(c,t):
    return 14 if t in ([5,6,14,15,16] if c==677 else [14,15,16,19]) else 3
if __name__=='__main__':
    dst=out/'contacts.mp4'
    enc=fm.write_frames(str(dst),(1152,720),fps=16,codec='libx264',quality=8)
    enc.send(None);frames=[]
    try:
        for c in (677,439):
            for t in range(20):
                im=drawpage(c,t)
                if (c,t) in [(677,6),(439,15)]:im.save(out/f'contact-{c}.png')
                for _ in range(repeat(c,t)):enc.send(im.tobytes());frames.append([c,t])
    finally:enc.close()
    dec=fm.read_frames(str(dst));info=next(dec)
    assert info['fps']==16 and tuple(info['size'])==(1152,720) and sum(1 for _ in dec)==len(frames)
    (out/'clip.json').write_text(json.dumps(dict(timeline=frames,fps=16,hashes={f:sha(out/f) for f in ('contacts.mp4','contact-677.png','contact-439.png')}))+'\n')
    print('Decoded',len(frames),'frames')
