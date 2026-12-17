from pathlib import Path
import json,html,hashlib
import numpy as np
def read(p):return json.loads(Path(p).read_bytes())
def a(i):return Path('research/artifacts/ed_v'+str(i)+'_dec17')
e=Path('../outputs/FDT_OPEN_SETS_20261217_evidence')
main=read(a(921)/'examples.json')
V=read(a(900)/'keys.json')
names=V['classes']
t=np.load(a(916)/'natural.npz')
tags=read(a('915b')/'examples.json')
groups={k['id']:k['members'][:6]for k in tags}
examples=[]
for v in main:
    m=v['local'];i=max(v['subsets'],key=v['subsets'].get)
    examples.append([v['word'],v['text'],names[np.argmax(v['broad'])],int(i),float(v['subsets'][i]),m])
en=[read(e/('english_'+str(i)+'.json'))for i in (912,920)]
pins=read(e/'audit.json')
assert len(en[1])==1792
rows=[[r['source'],r['outputs']['base'],p['outputs']['both'],r['outputs']['both'],r['answer'],r['outputs']['reverse'],r['outputs']['invert'],r['outputs']['negate']]for p,r in zip(*en)]
doc="""<!DOCTYPE html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FDT 의미 집합과 출력 비교</title>
<style>
body{max-width:1040px;margin:32px auto;padding:0 16px;background:#f5f5f1;color:#192e36;font:16px/1.6 system-ui,sans-serif;word-break:keep-all} section{background:white;border:1px solid #daddd8;border-radius:12px;padding:20px;margin:20px 0} h1,h2{line-height:1.25}h1{font-size:30px}h2{font-size:21px}small{color:#415f68}select,button,input{font:inherit;background:#e6f1f4;border:1px solid #89a9b7;border-radius:5px;padding:5px 10px;max-width:100%;margin:4px}button{cursor:pointer}div{overflow-wrap:anywhere} .track{background:#ebefeb;display:inline-block;width:50%;height:12px;margin:0 8px}.bar{display:block;height:100%;background:#14776d} #info{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:10px}article{border-top:2px solid #38737a;padding:10px}#raw{max-height:190px;overflow:auto;background:#edf2f1;padding:10px}strong{color:#175c67}p{margin:8px 0}#list{max-height:285px;overflow:auto}#list div{border-bottom:1px solid #e2e4e0;padding:5px}#out p{display:grid;grid-template-columns:120px 1fr} .warn{color:#933e18}
</style>
<small>FDT　/　영어 용례 연구　/　2026.12.17</small>
<h1>단어는 문맥에 따라 어떻게 갈라졌나</h1>
<p>저장된 결과를 살펴보는 오프라인 자료입니다. 첫 두 구역은 자율 분할 실험이며 마지막 구역은 별도 사건 표현 실험입니다.</p>
<section><h2>단어별 소속도</h2>
<select aria-label="단어" id="term"><option>order</option><option>see</option><option>head</option><option>light</option></select>
<p>막대는 같은 단어 안에서 나뉜 하위 집합의 소속도입니다. 서로 다른 단어의 하위 번호는 비교할 수 없습니다. 공통 집합은 1,567개 중 소속도가 가장 높은 집합입니다.</p><div id="info"></div></section>
<section><h2>공통 집합에서 함께 묶인 단어</h2>
<p>훈련 중 최대 소속도가 이 집합에 속한 용례가 30건 이상인 988개 집합을 표시합니다. 괄호 안은 훈련 용례 수입니다.</p>
<input id="find" placeholder="영단어 또는 집합 번호" aria-label="단어 또는 번호 검색"><div id="list"></div></section>
<section><h2>실제 영어 출력과 개입</h2><p>행 번호 0~1023은 기존 자료, 1024~1791은 새 자료입니다. 사건 2개와 마지막 질문으로 구성한 통제 과제입니다.</p>
<button onclick="set(993)">장문 오류</button><button onclick="set(384)">수동태</button><button onclick="set(640)">속성</button><button onclick="set(1080)">새 장문</button><br>
<button onclick="set(+num.value-1)">이전</button><input id="num" type="number" min="0" max="1791" value="993" aria-label="행 번호"><button onclick="set(+num.value+1)">다음</button>
<div id="raw"></div><div id="out"></div>
<p><small>비교 기준은 정답 문장입니다. 마지막 세 줄은 같은 잠재 상태에서 지정한 요소를 바꾼 결과입니다. 자동 하위 집합의 기여와 구분해 읽으세요.</small></p></section>
<script>
const [examples,tags,rows]=INSERT;
const $=s=>document.getElementById(s),num=$('num');
function el(p,tag,value,cl){let a=document.createElement(tag);a.textContent=value||'';p.append(a);if(cl)a.className=cl;return a}
function render(){let p=$('info');p.replaceChildren();for(let [w,s,b,k,pct,m] of examples){if(w!==$('term').value)continue;let a=el(p,'article');el(a,'b',s);el(a,'p',b+'  ·  공통 #'+k+'  '+(100*pct).toFixed(1)+'%');m.forEach((v,j)=>{let d=el(a,'div','하위 '+j);el(el(d,'span','','track'),'span','','bar').style.width=100*v+'%';el(d,'small',(100*v).toFixed(1)+'%')})}}
function show(){let p=$('list');p.replaceChildren();let s=$('find').value.trim().toLowerCase();for(let g of tags){let x=g.members.map(([k,n])=>k+' ('+n+')').join(', ');if(s&&!x.includes(s)&&s!=g.id)continue;el(p,'div','#'+g.id+'　'+x)}}
function set(v){v=Math.max(0,Math.min(1791,Math.floor(v||0)));num.value=v;let [s,...r]=rows[v];$('raw').textContent=s;let a=$('out');a.replaceChildren();r.forEach((text,k)=>{let d=el(a,'p');el(d,'strong',['기존','V912','V920','기준','역할 교환','속성 반전','부정 반전'][k]);el(d,'span',text,k<3&&text!==r[3]?'warn':'')})}
$('term').onchange=render;$('find').oninput=show;num.onchange=()=>set(+num.value);render();show();set(993)
</script></html>"""
payload=json.dumps([examples,tags,rows],ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')
with (e/'explorer.html').open('x',encoding='utf8')as f:f.write(doc.replace('INSERT',payload))
assert json.loads(payload)[2][993][3]==rows[993][4] and 'http:'not in doc
print((e/'explorer.html').stat().st_size)
