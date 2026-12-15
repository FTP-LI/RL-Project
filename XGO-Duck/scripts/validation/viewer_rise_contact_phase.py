"""Pack the checked contact samples into a standalone offline timeline."""
import csv,json,sys,hashlib
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/rise-contact-phase'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
data=[]
for tag in ['677','297']:
    signals=[]
    for r in read('head.csv' if tag=='677' else 'left.csv'):
        if r['arm'] not in ['alternate-a','alternate-b']:continue
        if tag=='677':
            if r['tag']!=tag:continue
            ms=int(r['end_ms']);force=r['head_bw']
        else:
            ms=20*(int(r['k'])-400)+int(r['ms_end']);force=r['left_bw']
        signals.append([ms,int(r['k']),r['arm'][-1],*[float(r[k]) for k in ['before_um','after_um']],float(force)*100])
    pair=[]
    for ms in sorted({r[0] for r in signals}):
        a,b=sorted([r for r in signals if r[0]==ms])
        assert a[:2]==b[:2] and a[2]=='a' and b[2]=='b'
        pair.append([ms,a[1],a[3:],b[3:]])
    assert [x[0] for x in pair]==list(range(4,(len(pair)+1)*4,4))
    data.append(pair)
assert len(data[0])==50 and len(data[1])==115
assert data[0][28][2][2]>12 and data[0][28][3][2]==0
assert all(data[1][j][2][0]>0>data[1][j][2][1] and data[1][j][2][2]==0 for j in (64,69,74))
html="""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>XGO-Duck接触时序复查</title>
<style>
*{box-sizing:border-box}body{background:#f3f6fa;color:#182f43;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0}main{max-width:1000px;padding:24px;margin:auto}
h1{font-size:26px;margin:4px 0}p{margin:6px 0 15px}button,select{font:inherit;border:1px solid #bdcdda;border-radius:8px;background:white;padding:6px 12px;color:#184864;cursor:pointer}button:disabled{color:#92a2b2}button:hover,select:hover{background:#e9f4ff}
header,nav,.line{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between}
.box{background:white;border:1px solid #d8e2ea;padding:18px;border-radius:12px;margin:12px 0}
b{font-weight:650}small,.note{color:#465f72;font-size:14px}#when{font-size:20px}
svg{display:block;width:100%;height:auto;overflow:visible}input{width:100%;accent-color:#205982;margin:12px 0}
table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #dfebef}th:first-child,td:first-child{text-align:left}tr:nth-child(2){color:#0f578f}tr:nth-child(3){color:#ac421d}
#readout{border-left:4px solid #117869;background:#e7f5f1;padding:10px 14px;margin:14px 0}a{color:#165c92}
@media(max-width:650px){main{padding:12px}.box{padding:12px}table{font-size:13px}td,th{padding:4px}button,select{padding:4px 7px}#when{font-size:17px}}
</style>
<main>
<header><h1>XGO-Duck接触时序复查</h1><select id="case" aria-label="切换场景"><option value="0">677号 · 头部</option><option value="1">297号 · 左脚</option></select></header>
<p class="note">两遍来自同一快照的最少等待3拍试验。每个点代表一次4ms求解，5个点组成一拍。</p>
<section class="box">
<div class="line"><b id="when"></b><span id="clock" class="note"></span></div>
<svg id="plot" viewBox="0 0 880 240" role="img" aria-label="两遍候选的载荷占体重百分比"></svg>
<input id="step" aria-label="求解序号" type="range" min="0" max="49" value="28">
<nav><button id="back">上一个4ms</button><button id="key">回到关键时刻</button><button id="next">下一个4ms</button></nav>
</section>
<section class="box">
<table><tr><th>遍次</th><th>求解前间隙</th><th>求解载荷</th><th>更新后间隙</th></tr>
<tr><td>候选甲</td><td id="a0"></td><td id="a2"></td><td id="a1"></td></tr>
<tr><td>候选乙</td><td id="b0"></td><td id="b2"></td><td id="b1"></td></tr></table>
<div id="readout" aria-live="polite"></div>
<div id="hint"></div>
</section>
<p class="note">间隙为正，最低点高于地面。间隙为负，碰撞网格进入地面。载荷为法向力占体重的百分比。折线只连接相邻样本，原接触标志继续用于评分。</p>
<a href="head.csv">头部原始表</a> · <a href="left.csv">左脚原始表</a> · <a href="timing.csv">接触标志与重算载荷</a>
</main>
<script>
const data=DATA_ARRAY;
const el=id=>document.getElementById(id), selector=el('case'), slider=el('step');
let group=0, seq, at;
const landmarks=[28,64], palette=['#175799','#bd451d'];
function show(i){
 at=Math.max(0,Math.min(seq.length-1,i));slider.value=at;
 const [ms,k,a,b]=seq[at],ref=group?400:347;
 el('when').textContent='第'+k+'步 · 第'+(at%5+1)+'次求解';
 el('clock').textContent='从第'+ref+'步算起 '+(ms-4)+'–'+ms+'ms';
 el('back').disabled=at===0;el('next').disabled=at===seq.length-1;
 [a,b].forEach((r,j)=>r.forEach((v,h)=>{el('ab'[j]+h).textContent=h===2?v.toFixed(2)+'%':(v>0?'+':'')+v.toFixed(3)+'μm'}));
 const msg=(a[2]>0)===(b[2]>0)?(a[2]>0?'两遍都受力。':'两遍载荷都为零。'):(a[2]>0?'甲受力，乙为零。':'乙受力，甲为零。');
 el('readout').textContent=msg+(group && at%5===4?' 这是第'+(k+1)+'步评分前的最后一次求解。':'');
 el('hint').textContent=group?'重点看第412步末次求解。甲组求解前脚底高出地面，更新后已进入接触范围。往后每隔5个点再看一次。':'重点看116ms，随后按一次“下一个4ms”。两遍的受力情况会对调。';
 const lo=Math.max(0,Math.min(seq.length-31,at-15)),hi=lo+30;
 const max=Math.max(5,5*Math.ceil(Math.max(...seq.slice(lo,hi+1).flatMap(p=>[p[2][2],p[3][2]]))/5));
 const X=n=>55+(n-lo)*26.6,Y=v=>194-146*v/max;
 let html='<text x="10" y="21" fill="#465f72">载荷占体重比例</text>';
 for(const v of [0,max/2,max])html+='<path d="M55 '+Y(v)+'H853" stroke="#dbe5ec"/><text x="49" y="'+(Y(v)+5)+'" text-anchor="end">'+v+'%</text>';
 for(let i=lo;i<=hi;i+=5)html+='<text x="'+X(i)+'" y="222" text-anchor="middle">'+seq[i][0]+'ms</text>';
 html+='<path d="M'+X(at)+' 34V198" stroke="#687e91" stroke-dasharray="4 3"/>';
 for(let j=0;j<2;j++){
 const col=palette[j];let pts='';
 for(let n=lo;n<=hi;n++)pts+=X(n)+','+Y(seq[n][j+2][2])+' ';
 html+='<text x="'+(675+j*91)+'" y="21" fill="'+col+'">候选'+'甲乙'[j]+'</text><polyline points="'+pts+'" fill="none" stroke="'+col+'" stroke-width="2.5" stroke-dasharray="'+(j?'6 3':'none')+'"/><circle cx="'+X(at)+'" cy="'+Y(seq[at][j+2][2])+'" r="'+(j?4:7)+'" fill="'+col+'"/>';
 }
 el('plot').innerHTML=html;
}
function change(){group=Number(selector.value);seq=data[group];slider.max=seq.length-1;show(landmarks[group])}
selector.onchange=change;slider.oninput=()=>show(Number(slider.value));el('next').onclick=()=>show(at+1);el('back').onclick=()=>show(at-1);el('key').onclick=()=>show(landmarks[group]);change();
</script></html>
""".replace('DATA_ARRAY',json.dumps(data,separators=(',',':')))
file=out/'review.html'
if '--write' in sys.argv:file.write_text(html,encoding='utf8',newline='\n')
assert file.read_text(encoding='utf8')==html
print('Verified offline slider data, 50 head and 115 foot intervals in two repeats.')
