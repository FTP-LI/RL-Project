"""Plot planned and measured displacement alongside the actual foot loads."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    folder = Path(__file__).resolve().parents[2] / "records/reports/getup-rearward-reserve"
    with (folder / "rearward-traces.csv").open() as source:
        rows = list(csv.DictReader(source))
    roles = json.loads((folder / "decision.json").read_bytes())["role_order"][1:]
    try:
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11, 10, 9))
    except ImportError:
        pass
    for font in map(Path, ["/mnt/c/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttc"]):
        if font.exists():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
            break
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), layout="constrained", sharex=True, sharey="row")
    for col, world in enumerate(("223", "428")):
        axes[0, col].set_title("场景" + world)
        for role, label, color, style in zip(roles, ["原控制一", "原控制二", "候选"], ["#66727D", "#363D45", "#006C8F"], ["-", ":", "-"]):
            window = [r for r in rows if r["role"] == role and r["world"] == world and 375 <= int(r["control"]) <= 425]
            assert [int(r["control"]) for r in window] == list(range(375, 426))
            t = [int(r["elapsed_ms"]) for r in window]
            for ax, field in zip(axes[:, col], ["actual_rearward_vs_first_mm", "left_load_bw", "right_load_bw"]):
                ax.plot(t, [float(r[field]) for r in window], style, color=color, label=label, lw=1.7)
            if role == roles[-1]:
                axes[0, col].plot(t, [float(r["planned_rearward_vs_first_mm"]) for r in window],
                                  "--", color="#AC600F", label="候选规划")
        for ax in axes[:, col]:
            ax.axvline(500, ls=":", color="#926739", lw=1)
        axes[2, col].set_xlabel("从第375拍起的时间（毫秒）")
    for ax, title in zip(axes[:, 0], ["相对原控制一后移（毫米）", "左脚载荷／体重", "右脚载荷／体重"]):
        ax.set_ylabel(title)
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    fig.savefig(folder / "rearward-transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
