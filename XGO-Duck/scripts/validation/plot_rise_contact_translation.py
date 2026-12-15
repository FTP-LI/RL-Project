"""Display static contact patterns in a common horizontal frame."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
font='/mnt/c/Windows/Fonts/msyh.ttc';fontManager.addfont(font)
mpl.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-translation'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
import gzip,json
data=json.loads(gzip.decompress((out/'native.json.gz').read_bytes()))['queries']
rows=read('pairs.csv')
fig,axes=plt.subplots(2,3,figsize=(13.5,7.9),gridspec_kw={'width_ratios':[1,1,1.65]})
fig.subplots_adjust(left=.07,right=.966,top=.795,bottom=.144,wspace=.37,hspace=.54)
fig.text(.045,.923,'只平移水平坐标，接触点会变吗？',fontsize=20,weight='bold',color='#182f48')
fig.text(.045,.858,'蓝圈和橙色叉分别表示同输入的两次记录。每行前两图使用同一局部坐标和比例，单位为毫米。',size=12)
for i,(tag,k,reg,t,ix,label) in enumerate([(677,2,'left',6,[0,3],'677号左脚'),(297,1,'head',8,[4,7],'297号头部')]):
    points=[]
    for q in data[:2]:
        shift={j:np.array([x,y]) for w,j,s,_,x,y in q['frames'] if w==tag and s==t}
        for j in ix:
            points.append(np.array([np.array([x,y])+shift[j] for w,n,s,r,g,x,y,*_ in q['hits'] if (w,n,s,r)==(tag,j,t,k)]))
    center=np.vstack(points).mean(0)
    radius=[43,.285][i]
    for col,name in enumerate(['原位','平移后']):
        ax=axes[i,col]
        for j in range(2):
            a=(points[col*2+j]-center)*1e3
            if not j:ax.scatter(*a.T,s=115,facecolors='none',edgecolors=blue,linewidths=1.8)
            else:ax.scatter(*a.T,s=45,c=orange,marker='x',linewidths=1.8)
        ax.set(xlim=(-radius,radius),ylim=(-radius,radius))
        ax.set_aspect('equal',adjustable='box')
        ax.set_title(f'{label}   {t*4}ms   {name}',size=11.8,weight='bold')
        ax.grid(color='#e0ebf1');ax.set_axisbelow(True)
    ax=axes[i,2]
    a=[r for r in rows if r['tag']==str(tag) and r['region']==reg]
    for side,c,key in [(-1,blue,'orig'),(1,orange,'shift')]:
        x=np.arange(0,41,4)
        y=[sum(int(r[key+'_flag']) for r in a if int(r['ms'])==ms) for ms in x]
        ax.bar(x+side*.78,y,width=1.48,color=c,label='原位' if side==-1 else '平移后')
        for time,n in zip(x,y):
            if n:ax.text(time+side*.78,n+.1,str(n),ha='center',c=c,size=10)
    ax.set(xticks=x,ylim=(0,5),yticks=range(5),xlabel='时间（ms）',ylabel='出现分歧的对数')
    ax.set_title(label+'   /   每个时刻8对',size=12,weight='bold')
    ax.legend(frameon=False,loc='upper left');ax.grid(axis='y',color='#e0ebf1');ax.set_axisbelow(True)
fig.text(.045,.048,'左右两遍点数不同或点集距离超过1mm记为分歧。每个时刻都从原记录单独取姿态，平移后没有继续模拟动作。'.replace('左右两遍','同组两遍'),color='#31516a')
fig.savefig(out/'comparison.png',dpi=110)
