"""Compare left hip pitch at the handoff."""
from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
if font.exists():fm.fontManager.addfont(str(font))
matplotlib.rcParams['font.family']=next(x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei'] if x in {f.name for f in fm.fontManager.ttflist})
matplotlib.rcParams['axes.unicode_minus']=False
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-delivery'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))

rows=read('hip.csv')
fig,axes=plt.subplots(2,3,figsize=(12,5.8))
for i,(w,ok,miss) in enumerate([(297,10,1),(439,14,2)]):
    for j,(key,label) in enumerate([('request','站立策略请求'),('sent','实际下发目标'),('measured','实测角')]):
        a=axes[i,j]
        for sid,color,name in [(ok,'#17755a','连续站稳150拍'),(miss,'#b04927','持稳不足150拍')]:
            y=[float(r[key]) for r in rows if int(r['id'])==sid and int(r['offset'])<=10]
            a.plot(range(len(y)),y,marker='.',c=color,label=name)
        a.axvline(2,c='#315987',ls=':',lw=1)
        if i==0:a.set_title(label)
        else:a.set_xlabel('交接后经过的拍数')
        if not j:a.set_ylabel(f'{w}号（rad）')
        a.spines[['top','right']].set_visible(False)
        a.grid(alpha=.12)
fig.subplots_adjust(left=.08,right=.98,top=.82,bottom=.18,wspace=.28,hspace=.25)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
fig.text(.5,.02,'第0拍是首次交接，虚线为40ms后的第2拍。实测角是本拍发指令前的读数，各图纵轴范围不同。',ha='center')
fig.savefig(out/'pitch.png',dpi=110)
