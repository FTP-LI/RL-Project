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
out=Path(__file__).resolve().parents[2]/'records/reports/rise-spin-order'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
rows=read('slots.csv')
detail=read('events.csv')
fig=plt.figure(figsize=(13.5,8.8))
grid=fig.add_gridspec(2,2,left=.08,right=.97,top=.835,bottom=.135,wspace=.23,hspace=.5,height_ratios=[.9,1])
fig.text(.08,.942,'677号  /  把基准与候选的运行位置交换',color='#163954',fontsize=20)
fig.text(.08,.892,'每格是第401至550步中合格的拍数，满分150拍。蓝色为基准，橙色为右膝单拍减量。每次均从第356步恢复。',fontsize=12)
from matplotlib.patches import Rectangle
for j,(sched,name) in enumerate([('ABBA','原顺序'),('BAAB','交换顺序')]):
    a=fig.add_subplot(grid[0,j]);a.set_title(name,loc='left',fontsize=14)
    a.set(xlim=(0,4),ylim=(0,2))
    for r in rows:
        if r['schedule']!=sched:continue
        x=int(r['slot'])-1;y=2-int(r['group']);color=blue if r['mode']=='baseline' else orange
        a.add_patch(Rectangle((x+.02,y+.05),.96,.9,color=color,alpha=.1))
        a.add_patch(Rectangle((x+.04,y+.09),.92*int(r['stable'])/150,.08,color=color))
        a.text(x+.5,y+.6,('基准' if color==blue else '候选')+'甲乙'[int(r['arm'][-1]=='b')]+'\n'+r['stable'],ha='center',va='center',color=color,fontsize=14)
    for sp in a.spines.values():sp.set_visible(False)
    a.set_xticks(np.arange(4)+.5,['第1位','第2位','第3位','第4位']);a.set_yticks([1.5,.5],['第一组','第二组'])
    a.tick_params(length=0)
    a=fig.add_subplot(grid[1,j]);a.set_title(name+'下四遍候选的躯干倾角',loc='left')
    for c,key in zip([blue,teal,orange,purple],['1-probe-a','1-probe-b','2-probe-a','2-probe-b']):
        series=[r for r in detail if r['schedule']==sched and r['arm']==key]
        a.plot([int(r['k']) for r in series],[float(r['tilt']) for r in series],color=c,lw=2,label=['第一组','第二组'][int(key[0])-1]+'甲乙'[int(key[-1]=='b')])
    a.axhline(15,ls='--',lw=1,color='#293952')
    a.axvline(401,ls=':',lw=1,color='#293952')
    a.set_ylim(0,max(20,1.07*max(float(r['tilt']) for r in detail if r['mode']=='probe')))
    a.legend(fontsize=9,ncol=2,loc='upper left');a.set_ylabel('倾角（度）');a.set_xlabel('控制步')
    a.set_xticks([391,396,401,406,411,416,421,425]);a.grid(axis='y',color='#dce5eb',zorder=-1)
fig.text(.08,.046,'下排曲线分别代表四次候选重放。竖线为第401步，横线为15°。倾角只是一项判据，其余条件也需逐拍合格。',fontsize=11,color='#314b60')
fig.savefig(out/'comparison.png',dpi=110)
