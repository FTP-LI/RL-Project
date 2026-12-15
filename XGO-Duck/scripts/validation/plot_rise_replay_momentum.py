"""Match original geometry and fixed sequences before reviewing the pulse."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-replay-momentum'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
f,axes=plt.subplots(2,2,figsize=(13.3,8.1))
f.subplots_adjust(left=.085,right=.965,top=.80,bottom=.13,hspace=.55,wspace=.26)
f.text(.05,.926,'起身交接  /  固定执行器输入后，受力仍会变化',size=19,color='#17344e',weight='bold')
f.text(.05,.863,'上排为原双膝反馈的两遍记录，下排为固定输入重放。时间从第347步开始计算。',size=12)
for ax in axes.flat:
    ax.grid(axis='y',color='#dfebf2');ax.set_axisbelow(True)
for j,(t,event) in enumerate([('677',24),('297',32)]):
    ax=axes[0,j]
    a=[r for r in read('history.csv') if r['tag']==t and int(r['elapsed'])<=60]
    x=[int(r['elapsed']) for r in a]
    ax.axvspan(event,event+4,color='#f6e4bd',alpha=.85)
    ax.plot(x,[float(r['H_norm']) for r in a],color=blue,lw=2,marker='o',ms=4)
    ax.set_title(t+'号   |   整机角动量差',loc='left',weight='bold')
    ax.set(xlabel='时间（ms）',ylabel='向量差的长度（mN·m·s）',xticks=range(0,61,8),ylim=(0,.36 if j else .04))
    ax.text(.02,.89,f'{event}–{event+4}ms',transform=ax.transAxes,color=orange)
    ax=axes[1,j]
    region=['left','head'][j]
    b=[r for r in read('distribution.csv') if r['tag']==t and r['mode']=='motor' and r['region']==region and int(r['elapsed'])==event]
    assert len(b)==8
    v=[float(r['cop_mm']) if not j else float(r['total_mNm']) for r in b]
    ax.bar(range(8),v,color=[teal if int(r['first']) else '#a1b7cc' for r in b],width=.58)
    ax.set_xticks(range(8),[str(int(r['one'].split('-')[1]))+('甲' if r['one'][-1]=='a' else '乙') for r in b])
    ax.set_title(['677号   |   24ms左脚压力中心距离','297号   |   32ms头部地面力矩差'][j],loc='left',weight='bold')
    ax.set(ylabel=['距离（mm）','向量差的长度（mN·m）'][j],xlabel='组号与输入序列',ylim=(0,7.45))
    for k,n in enumerate(v):
        ax.text(k,n+.16,format(n,'.2f') if n>=.01 else '<0.01',ha='center',size=10)
f.text(.05,.025,'绿色表示紧接着的4ms内，角动量差首次超过0.01mN·m·s。上下两排的重放条件不同，不能逐次对应。',color='#334b65')
f.savefig(out/'comparison.png',dpi=135)
plt.close(f)
from PIL import Image,ImageDraw,ImageFont
def ft(n):return ImageFont.truetype(font,n)
ink='#15344b'
cases=[]
for t,idx,k,cx,cy,width in [('677',[0,3],2,26,38,82),('297',[4,7],1,-21.84,-71.8,.84)]:
    with np.load(out/('motor-'+t+'.npz')) as z:
        c=z['contacts'][idx,:20].astype(float)
        p=(c[...,1:3]-z['com'][idx,:20,None,:2])*1000
        cases.append((t,k,cx,cy,width,c,p))
frames=[]
for i in range(20):
    ms=i*4
    im=Image.new('RGB',(1000,740),'#f3f7fa');dr=ImageDraw.Draw(im)
    def text(x,y,s,n=19,color=ink,anchor='lm'):
        dr.text((x,y),s,font=ft(n),fill=color,anchor=anchor)
    text(34,37,'逐次固定输入   /   同一序列的两次重放',27)
    text(958,37,f'第{347+i//5}步  +{ms%20}ms     已过{ms}ms',22,blue,'rm')
    text(35,82,'圆点为受力点，面积与垂直力成正比。十字为压力中心。每列采用独立放大比例。',19)
    for j,(t,k,cx,cy,width,c,p) in enumerate(cases):
        x=30+483*j
        text(x+225,127,['677号左脚   /   第1组甲','297号头部   /   第2组乙'][j],22,ink,'mm')
        for side in (0,1):
            y=155+226*side;color=[blue,orange][side]
            dr.rounded_rectangle((x,y,x+454,y+213),13,fill='white')
            mask=(c[side,i,:,0]==k)&(c[side,i,:,6]>0)
            F=c[side,i,mask,6];P=p[side,i,mask]
            text(x+19,y+38,'第一次' if not side else '第二次',21,color)
            text(x+19,y+87,f'{len(F)}个点   {sum(F):.3f}N',18)
            text(x+19,y+161,'标尺 '+['20mm','0.2mm'][j],16)
            dr.line((x+19,y+180,x+19+182*[20,.2][j]/width,y+180),fill=ink,width=3)
            if len(F):
                coords=(P-[cx,cy])*[182/width,-182/width]+[x+321,y+105]
                for (a,b),v in sorted(zip(coords,F),key=lambda p:-p[1]):
                    r=11*np.sqrt(v)
                    dr.ellipse((a-r,b-r,a+r,b+r),fill=color,outline="white")
                    dr.ellipse((a-1,b-1,a+1,b+1),fill=ink)
                a,b=np.average(coords,axis=0,weights=F)
                for dx,dy in [(9,0),(0,9)]:
                    for w,col in [(5,'white'),(3,'#172938')]:
                        dr.line((a-dx,b-dy,a+dx,b+dy),fill=col,width=w)
            else:text(x+321,y+105,'无受力点',19,'#728ca2','mm')
        if (j,ms) in [(0,24),(1,32),(1,36)]:
            text(x+224,638,{24:'同为4点，压力中心相差6.01mm',32:'一遍2个点，一遍1个点',36:'第一遍卸载，第二遍仍受力'}[ms],21,orange,'mm')
    text(34,690,'俯视图以整机质心为参照，每次前进4ms。关键帧延长停留。',17)
    dr.line((34,718,962,718),fill='#d3e2eb',width=6)
    dr.line((34,718,34+928*(i+1)/20,718),fill=teal,width=6)
    frames.append(im)
    if ms in (24,32):im.save(out/f'contacts-{ms}.png')
frames[0].save(out/'contacts.gif',save_all=True,append_images=frames[1:],loop=0,duration=[1700 if i in (6,8,9) else 320 for i in range(20)],disposal=2)

with Image.open(out/'contacts.gif') as check:
    assert check.n_frames==20
    for k in range(20):
        check.seek(k);check.load()
        assert check.info['duration']==(1700 if k in (6,8,9) else 320)
    print('Verified 20 timestamps, 3 extended holds')
