"""Render a comparison from the independently checked tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-unload-duration'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
from matplotlib.patches import Rectangle
fig,ax=plt.subplots(figsize=(13.4,5.7))
ax.set_xlim(-.4,24.2);ax.set_ylim(-1.9,6.6);ax.axis('off')
ax.text(-.2,6.1,'起身交接  /  发令前的60ms',fontsize=20,weight='bold',color='#143351')
ax.text(-.2,5.32,'蓝色表示头部无垂直力，橙色表示有力。每格4ms，每五格是一拍。右侧为当前接触保护与随后站稳成绩。',fontsize=12)
rows=read('decisions.csv')
for x,title in [(1.6,'场景与时刻'),(8.38,'发令前15次求解'),(14.5,'累计'),(16.4,'最长'),(18.7,'头部接触'),(21.95,'站稳拍数')]:
    ax.text(x,4.35,title,ha='center',size=11,weight='bold')
for i,(tag,k) in enumerate([('297',352),('677',355)]):
    for j,arm in enumerate(['alternate-a','alternate-b']):
        y=3.42-i*2.28-j*.89
        r,=[a for a in rows if a['arm']==arm and a['tag']==tag and int(a['k'])==k]
        ax.text(1.6,y,f'{tag}号{"甲乙"[j]}   第{k}步',ha='center',va='center')
        for n,ch in enumerate(r['force_bits'][1:]):
            ax.add_patch(Rectangle((3.67+n*.63,y-.305),.56,.61,color=blue if ch=='0' else orange,lw=0))
        for n in (5,10):ax.axvline(3.635+n*.63,ymin=(y+1.51)/8.5,ymax=(y+2.29)/8.5,color='#143351',lw=1)
        for x,label in [(14.5,r['total']+'ms'),(16.4,r['longest']+'ms'),(18.7,'有' if r['head']=='1' else '无'),(21.95,r['stable']+'/150')]:
            ax.text(x,y,label,ha='center',va='center',color=teal if r['stable']=='150' else '#33485a',weight='bold')
for n,tag in enumerate(['−60ms','−40ms','−20ms','决策时刻']):
    ax.text(3.64+n*3.15,-.55,tag,ha='center',size=10,color='#344d63')
ax.text(-.2,-1.46,'每对以较早交接的步号对齐。当前接触标记单独读取，不能用最后一个色块代替。站稳按第401至550步评分。',size=11,color='#344d63')
fig.subplots_adjust(left=.035,right=.985,bottom=.02,top=.985)
fig.savefig(out/'comparison.png',dpi=105)
