"""A self-contained viewer of the 150-step hold for all 896 worlds. No server or hardware."""
import csv, json, sys
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parents[2]/'records/reports/rise-knee-batch'
def rows(name):
    with (out/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))
with np.load(out/'conditions.npz') as t:
    roles=t['arms'].tolist()
    assert roles==['selected-first','selected-repeat','phase-a','phase-b']
    assert t['conditions'].tolist()==['tilt','speed','height','left','right','active','joint']
    holds=t['flags'][:,300:450,:]
cases={(v['role'],int(v['world'])):v for v in rows('worlds.csv')}
switches={(v['role'],int(v['world'])):v for v in rows('handoff.csv')}
def track(i,w):
    key=roles[i],w
    v=cases[key]
    line=holds[i,:,w]
    edges=np.r_[0,np.flatnonzero(np.diff(line))+1]
    runs=np.column_stack((edges,line[edges])).tolist()
    assert np.array_equal(line,np.repeat(line[edges],np.diff(np.r_[edges,len(line)])))
    assert bool(int(v['terminal']))==bool((line==0).all())
    return [v['entry'],int(switches.get(key,{}).get('effective',0)),int(v['timely']),int(v['roll']),int(v['complete']),runs]
data=[[cases[roles[0],w]['requested'],cases[roles[0],w]['actual'],[track(i,w) for i in range(4)]] for w in range(896)]
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>起身复验｜逐拍读数</title>
<style>
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;background:#f2f6f5;color:#142f39;max-width:930px;padding:20px;margin:auto}
h1{font-size:clamp(23px,4vw,33px);margin:10px 0}p{margin:9px 0}label,button,input,select{font:inherit}
button,input,select{border:1px solid #b6c7c8;border-radius:7px;padding:4px 8px;color:inherit;background:white;max-width:100%}
button{cursor:pointer}button:hover,button[aria-pressed=true]{background:#134e54;color:#fff}
header,article{background:#fff;border-radius:12px;padding:12px 18px;margin:10px 0}nav,section{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
output,strong{font-weight:bold}small{color:#425b6c}input[type=range]{accent-color:#14585e;flex:1;min-width:90px}
.strip{height:20px;position:relative;background:#198574;margin:9px 0;cursor:crosshair}
.strip i,.strip b{position:absolute;height:100%;top:0;background:#cc5035}.strip b{background:black;top:-4px;width:3px;height:28px;outline:1px solid white}
.ok{color:#07685b}.bad{color:#ac391e}a{color:#145b77}article section{justify-content:space-between}
</style>
<h1>最后3秒，哪一拍失去了支撑？</h1>
<p>同一批初态，左侧步号从401开始，右端到550。每一拍20ms。绿色为该拍全项合格，橙红色为至少一项失分。</p>
<header><nav id="pick"><label>场景 <input id="world" type="number" min="0" max="895" value="297"></label></nav>
<p id="pose"></p><section><button id="back">上一拍</button><input type="range" min="401" max="550" id="step" value="401" aria-label="选择步号">
<button id="next">下一拍</button><output id="time"></output></section>
<small>点击色带跳至对应步。先选297号，再试677号和439号。输入0至895可查看任意场景。</small></header>
<main id="arms"></main>
<p>交接步指站立控制器接手的时刻。“改令”表示在原控制本可交接时，实际收到的目标与同状态原指令不同。三项通过要求按时起身、最后150拍全合格和第600步滚翻准入。准入后还要另测滚翻及后续动作。</p>
<a href="README.md">复验说明</a> · <a href="worlds.csv">逐例结果</a> · <a href="postures.csv">两种姿态分组</a> · <a href="batch.mp4">同步慢放</a>
<script>
const cases=__DATA__;
const by=id=>document.getElementById(id),who=by("world"),tick=by("step");
const names=["原控制甲","原控制乙","候选甲","候选乙"];
const basis={"left-side":"左侧卧","right-side":"右侧卧",prone:"俯卧",supine:"仰卧"};
const conditions=["倾角超限","转速超限","高度偏差超限","左脚失去接触","右脚失去接触","控制未激活","关节越界"];
const yn=b=>b?"通过":"未通过";
const buttons=[152,176,223,297,404,428,439,677,465].map(w=>{
 let b=document.createElement('button');b.textContent=w;b.onclick=()=>{who.value=w;show()};by("pick").appendChild(b);return b});
function displayTrack(r,j,k){
 const [entry,changed,timely,roll,complete,runs]=r;
 let mask=0,good=0,blocks="";
 runs.forEach(([p,v],i)=>{const n=(i+1<runs.length?runs[i+1][0]:150)-p;
 if(p<=k-401)mask=v;
 if(v===0)good+=n;else blocks+='<i style="left:'+p/1.5+'%;width:'+n/1.5+'%"></i>';});
 const why=conditions.filter((_,i)=>mask&(1<<i)).join("、")||"本拍合格";
 return '<article><section><strong>'+names[j]+'　'+good+'/150</strong><span class="'+(mask?'bad':'ok')+'">'+why+'</span><b>三项'+yn(complete)+'</b></section>'+
 '<div class="strip">'+blocks+'<b style="left:'+(k-400.5)/1.5+'%"></b></div><small>交接步 '+(entry||'无记录')+(changed?'（改令）':'')+'　按时起身'+yn(timely)+'　滚翻准入'+yn(roll)+'</small></article>'
}
function show(){
 if(!who.value||!Number.isInteger(+who.value)||!cases[+who.value]){by("pose").textContent="请填写0至895的整数";by("arms").innerHTML="";return}
 const [req,actual,rows]=cases[+who.value],k=+tick.value;
 buttons.forEach(b=>b.setAttribute("aria-pressed",+b.textContent===+who.value));
 by("pose").textContent="请求姿态　"+(basis[req]||req)+"　实际落地　"+(basis[actual]||actual);
 by("time").textContent="第"+k+"步　+"+(k-401)*20+"ms";
 by("arms").innerHTML=rows.map((r,j)=>displayTrack(r,j,k)).join("");
}
who.oninput=tick.oninput=show;
by("next").onclick=()=>{tick.stepUp();show()};by("back").onclick=()=>{tick.stepDown();show()};
by("arms").onclick=e=>{const strip=e.target.closest(".strip");if(strip){
 const rect=strip.getBoundingClientRect();tick.value=401+Math.floor(150*(e.clientX-rect.left)/rect.width);show()}};
show()
</script></html>
"""
page=page.replace('__DATA__',json.dumps(data,separators=(',',':')).replace('<',r'\u003c'))
file=out/'review.html'
if '--write' in sys.argv:file.write_text(page,encoding='utf8',newline='\n')
assert file.read_bytes()==page.encode()
print('Verified the offline viewer, 3584 timelines and',holds.size,'terminal state flags')
