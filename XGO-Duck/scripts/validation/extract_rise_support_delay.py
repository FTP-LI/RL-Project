"""Read the exact scoring start from the published film, using its nonuniform clock."""
from pathlib import Path
import json, hashlib,subprocess
import imageio_ffmpeg as ff
out=Path(__file__).resolve().parents[2]/'records/reports/rise-support-delay'
for prefix in ('','watch-'):
    info=json.loads((out/(prefix+'clip.json')).read_bytes())
    src=out/(prefix+'rise.mp4')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==info['sha256']
    frame=info['steps'].index(401)
    subprocess.run([ff.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(src),'-vf',f"select='eq(n,{frame})'",'-frames:v','1',str(out/(prefix+'step-401.png'))],check=True)
    print(src.name,frame,info['steps'][frame])
