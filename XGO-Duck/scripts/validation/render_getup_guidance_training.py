"""Render the complete aligned training episode and plot progress for the two PPO arms."""
import json
import os
from pathlib import Path
import subprocess
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from check_getup_35_transfer import ROOT


def main():
    out=ROOT/'records/reports/getup-release-guidance';p=json.loads((out/'protocol.json').read_bytes())
    files=[]
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,figsize=(7,5),layout='constrained',sharex=True)
    for role,run in p['runs'].items():
        folder=ROOT/'records/experiments'/run
        rows=[json.loads(line) for line in (folder/'learning-metrics.jsonl').read_text().splitlines()]
        assert len(rows)==17
        for ax,key,scale in zip(axes,('stable','drift_rms'),(100,1)):
            ax.plot([r['update'] for r in rows],[scale*r[key] for r in rows],label=role,marker='.')
        clip,=[r for r in json.loads((folder/'clips.json').read_bytes()) if r['full_action']]
        assert clip['frames']==201 and clip['episode_times_seconds'][-1]==8
        files.append(folder/clip['file'])
    for ax,label in zip(axes,('Stable at last sample (%)','Replay RMS change (rad)')):
        ax.set_ylabel(label);ax.legend(frameon=False)
    axes[-1].set_xlabel('PPO update');fig.savefig(out/'learning.png',dpi=150);plt.close(fig)
    video=out/'paired-training.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-v','error','-i',str(files[0]),'-i',str(files[1]),
        '-filter_complex','[0:v][1:v]hstack=inputs=2[v]','-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(video)],check=True)
    frames=imageio_ffmpeg.read_frames(str(video));metadata=next(frames);assert sum(1 for _ in frames)==201
    print(metadata['size'],metadata['fps'],video,flush=True)


if __name__=='__main__':main()
