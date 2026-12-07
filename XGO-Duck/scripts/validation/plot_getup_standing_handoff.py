"""Plot actual loading and uprightness around the first standing-policy command."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


def main(key="getup_upright_transfer"):
    folder=Path(__file__).resolve().parents[2]/"records/reports"/key.replace("_","-")
    if not (folder/"transfer-response.csv").exists():
        return
    with (folder/"transfer-response.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    roles=json.loads((folder/"decision.json").read_bytes())["role_order"][1:]
    try:
        from kernel import apply_figure_style
        apply_figure_style(sizes=(10,9,8))
    except ImportError:
        pass
    for font in map(Path,["/mnt/c/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/msyh.ttc"]):
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
            break
    worlds=[w for w in ("223","428") if any(r["world"]==w for r in rows)]
    fig,axes=plt.subplots(3,len(worlds),figsize=(5*len(worlds),7),squeeze=False,layout="constrained",sharex=True,sharey="row")
    labels=["8度原控制一","8度原控制二","15度接手"] if key=="getup_transfer_tilt" else ["后移原路径一","后移原路径二","站立接手"]
    if key=="getup_dwell_timing":labels=["原等待一","原等待二","缩短等待"]
    for col,w in enumerate(worlds):
        axes[0,col].set_title("场景"+w)
        for role,label,color,style in zip(roles,labels,["#637789","#242D36","#BE571A"],["-",":","-"]):
            subset=[r for r in rows if r["world"]==w and r["role"]==role]
            for ax,field,t in zip(axes[:,col],["tilt_deg","left_load_at_control_bw","right_load_at_control_bw"],["posture_ms","command_ms","command_ms"]):
                ax.plot([float(r[t]) for r in subset],[float(r[field]) for r in subset],style,color=color,label=label,lw=1.7)
        for ax in axes[:,col]:
            ax.axvline(0,color="#68745D",ls="--",lw=1)
        axes[0,col].axhline(15,color="#798775",ls=":",lw=1)
        axes[2,col].set_xlabel("相对首次站立指令的时间（毫秒）")
    for ax,label in zip(axes[:,0],["机身倾角（度）","左脚载荷／体重","右脚载荷／体重"]):
        ax.set_ylabel(label)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(folder/"handoff-load-and-tilt.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("stage",nargs="?",default="getup_upright_transfer")
    main(parser.parse_args().stage)
