"""Plot measured neck motion and the load actually borne by each foot during the matched getup."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
try:
    from kernel import apply_figure_style
except ImportError:
    apply_figure_style=None


def main():
    out=Path(__file__).resolve().parents[2]/'records/reports/getup-supported-neck-return'
    with (out/'neck-response.csv').open() as f:rows=list(csv.DictReader(f))
    if apply_figure_style:apply_figure_style(sizes=(11,10,9))
    font=Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    fig,axes=plt.subplots(3,2,figsize=(9,7.2),layout='constrained',sharex=True,sharey='row')
    for col,world in enumerate(('223','428')):
        selected=lambda role:[r for r in rows if r['world']==world and r['role']==role]
        orig=selected('folded-neck-first');rep=selected('folded-neck-repeat');cand=selected('supported-neck-return')
        assert len(orig)==len(rep)==len(cand)==150
        time=[float(r['elapsed_ms'])/1000 for r in cand]
        values=lambda arr,key:[float(r[key]) for r in arr]
        ax=axes[0,col];ax.set_title('场景'+world)
        for group,key,color,style,label in [(orig,'before_rad','#344454','-','原控制实测一'),(rep,'before_rad','#888888',':','原控制实测二'),(cand,'sent_rad','#B36B1C','--','候选指令'),(cand,'before_rad','#145F85','-','候选实测')]:
            ax.plot(time,values(group,key),style,color=color,label=label,lw=1.55)
        for j,side in enumerate(('left','right'),1):
            ax=axes[j,col];field=side+'_load_bw'
            ax.plot(time,values(orig,field),color='#84929C',lw=1.2,label='原控制一')
            ax.plot(time,values(rep,field),':',color='#414A53',lw=1,label='原控制二')
            ax.plot(time,values(cand,field),color='#145F85',lw=1.8,label='候选')
            if j==2:ax.set_xlabel('从第400拍起的时间（秒）')
    for ax,name in zip(axes[:,0],['颈部角（弧度）','左脚载荷／体重','右脚载荷／体重']):ax.set_ylabel(name)
    axes[0,0].legend(loc='best',frameon=False,fontsize=8,ncol=2);axes[1,0].legend(loc='best',frameon=False,fontsize=8)
    fig.savefig(out/'neck-and-foot-load.png',dpi=175);plt.close(fig)
if __name__=='__main__':main()
