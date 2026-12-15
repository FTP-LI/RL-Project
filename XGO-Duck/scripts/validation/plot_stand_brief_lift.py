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
out=Path(__file__).resolve().parents[2]/'records/reports/stand-brief-lift'
def read(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
blue,orange,teal,purple='#175da0','#bd431c','#12785d','#7253a5'
f,axes=plt.subplots(1,2,figsize=(13.5,5.8),gridspec_kw={'width_ratios':[1.2,1]})
f.subplots_adjust(left=.068,right=.963,bottom=.23,top=.755,wspace=.3)
f.text(.046,.919,'短暂离地  /  为什么少了7个误判窗口，仍保留原方法？',size=18,weight='bold',color='#16344e')
f.text(.046,.836,'复遍677号。左图比较两腿10个关节中最大的位移偏差，右图只统计包含这一编号的连续150拍窗口。',size=11)
ax=axes[0]
a=[r for r in read('cases.csv') if r['world']=='677' and r['group']=='repeat']
for k in [414,424]:
    b=[r for r in a if int(r['event'])==k]
    x=[int(r['k']) for r in b];y=[float(r['error']) for r in b]
    ax.plot(x,y,color=blue,marker='o',lw=2)
    ax.scatter([k],[y[2]],s=92,c=orange,marker='X',zorder=3)
    ax.text(k,y[2]-.38,'失去接触',ha='center',va='top',color=orange,size=10)
picked=read('changes.csv')
ax.scatter([int(r['step']) for r in picked],[float(r['error']) for r in picked],facecolors='white',edgecolors=purple,s=53,zorder=4)
ax.annotate('第418步',xy=(418,3.003418),xytext=(419.3,4.04),arrowprops=dict(arrowstyle='->',color=purple),size=10,color=purple)
ax.axhline(float(read('results.csv')[0]['limit']),linestyle='--',color=teal)
ax.text(412.9,3.22,'首遍上限',color=teal,ha='center')
ax.annotate('第415步已恢复接触',xy=(415,4.9963),xytext=(417,5.16),arrowprops=dict(arrowstyle='->',color='#566779'),size=10)
ax.set(xlabel='控制步（空心圆为误拦）',ylabel='位移偏差（位置刻度）',ylim=(0,5.8),xticks=[412,414,416,418,422,424,426])
ax.set_title('失去接触时，偏差均低于上限',loc='left',weight='bold',size=12)
ax=axes[1]
# Read the actual per-world window changes, not the aggregate window totals.
rows=[r for r in read('changes.csv') if r['role']=='selected-repeat' and r['world']=='677']
drop={int(r['step']) for r in rows}
before=[int(r['end']) for r in read('incorrect.csv') if r['role']=='selected-repeat' and r['world']=='677' and r['method']=='original']
after=[int(r['end']) for r in read('incorrect.csv') if r['role']=='selected-repeat' and r['world']=='677' and r['method']=='screen']
assert drop=={415,418} and set(before)-set(after)==set(range(561,568))
for i,(xs,c) in enumerate([(after,blue),(before,orange)]):
    ax.bar(xs,[.46]*len(xs),bottom=i-.23,color=c,width=.83)
    ax.text(574,i,str(len(xs))+'个',va='center',color=c)
ax.set(yticks=[0,1],yticklabels=['增加检查','原方法'],xticks=range(561,575,3),xlabel='窗口结束步',xlim=(559.8,576.8),ylim=(-.6,1.65))
ax.set_title('第561至567步结束的窗口被排除',size=12,loc='left',weight='bold')
for ax in axes:ax.grid(axis='y',color='#e2edf1');ax.set_axisbelow(True)
f.text(.048,.055,'第415、418步均为正常支撑，却被新增检查排除。第414、424步实际失去接触，新增检查仍然放行。',color='#334c64',size=11)
f.savefig(out/'comparison.png',dpi=108)
