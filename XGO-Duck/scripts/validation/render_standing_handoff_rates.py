"""Plot sensor and simulator tilt rates on a common standing-entry clock."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kernel import apply_figure_style

folder = Path(__file__).resolve().parents[2] / "records/reports/standing-handoff-motion"
rows = list(csv.DictReader((folder / "physical-timeline.csv").open()))
apply_figure_style(sizes=(10, 9, 8))
fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True, sharey=True)
for col, world in enumerate((404, 672, 677)):
    for row, arm in enumerate(("selected-first", "selected-repeat")):
        ax = axes[row, col]
        points = [p for p in rows if int(p["world"]) == world and p["arm"] == arm and -100 <= int(p["ms"]) <= 300]
        time = [int(p["ms"]) for p in points]
        for field, label, color in (("tilt_rate", "Simulated", "#225c88"), ("observed_rate", "Sensor input", "#ae5525")):
            ax.plot(time, [float(p[field]) for p in points], label=label, color=color)
        ax.axvline(0, color="#666", lw=0.8)
        ax.axhline(10, color="#777", ls=":", lw=0.9, label="10 deg/s")
        loss = next((int(p["ms"]) for p in points if int(p["ms"]) >= 0 and min(int(p["left"]), int(p["right"])) == 0), None)
        if loss is not None:
            ax.axvline(loss, color="#694078", ls="--", label="First foot loss")
        ax.set_title(f"World {world}, run {row + 1}")
        if col == 0:
            ax.set_ylabel("Outward tilt rate (deg/s)")
        if row == 1:
            ax.set_xlabel("Time from handoff (ms)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4)
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(folder / "handoff-rates.png", dpi=155)
