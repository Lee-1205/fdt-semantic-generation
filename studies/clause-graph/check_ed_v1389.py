"""V1389. Freeze third vocabulary panel and derive frequent coordination prototypes from training utterances only."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==3 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
def build():
    names='Norris Descartes Rhodes Hawking Tolstoy Copernicus'.split()
    nouns='chimpanzee seashell boar weasel lorry squid'.split()
    pools=[read(1093,'train_words'),read(1199,'fit_source'),read(1093,'dev_words'),read(1121,'words')]+[read(i,'source')for i in [1157,1170,1178,1186,1195,1199,1211,1216,1266,1272,1279,1286,1291,1296,1300,1303,1308,1311,1322,1330,1333,1338,1365,1381]]
    vocab=set(read(1096,'roots'))
    seen={w.lower()for rows in pools for row in rows for w in row}
    assert all(w.lower()in vocab-seen for w in names+nouns) and all((w[:-1]+'ies'if w.endswith('y')else w+'s')not in seen for w in nouns)
    items=[];targets=[]
    def add(key,parts):
        s=[];ev=[];edges=[]
        for (left,verb,right,link)in parts:
            if s:s.append(['and','but','or'][(len(edges)+key[1])%3])
            u=len(s);k=len(ev)
            s.extend(left);p=len(s);s.append(link)
            v=len(s);s.extend(right);q=len(s)
            ev.extend([dict(core=list(range(u,p)),head=[u,u+verb,p-1]),dict(core=list(range(v,q)),head=[v,v+1,q-1])])
            edges.append([k,k+1,p,link])
            assert s[u+verb] in verbs and s[v+1]in ('draws','sees','paints','finds') and q-v==4
        items.append(s+['.']);targets.append(dict(group=key,events=ev,edges=edges))
    verbs=['invite','meet','call','consult']
    expanded=[]
    for i,x in enumerate(names):
        a=names[(i+2)%6];b=names[(i+1)%6]
        for j,word in enumerate(verbs):
            for rev in (0,1):
                h,t=(a,x)if rev else(x,a)
                for neg in (0,1):
                    for link in ('before','after','if','unless'):
                        for quant in ('three','five'):
                            left=[h,'might']+(['not']if neg else[])+[word,t]
                            right=[b,('draws','sees','paints','finds')[j],quant,nouns[i]+'s']
                            if nouns[i].endswith('y'):right[-1]=nouns[i][:-1]+'ies'
                            cells=(left,2+neg,right,link)
                            add(['novel',i,j,rev,neg,link,quant],[cells]);expanded.append(cells)
    rng=np.random.default_rng(1389)
    subset=rng.permutation(len(expanded))[:256]
    for i in range(2):
        data=[expanded[t] for t in subset[i*128:i*128+128]]
        add(['longer',i],data)
    assert len(set(map(tuple,items)))==len(items)==770
    assert all(len(t['events'])==2*len(t['edges'])for t in targets)
    tick();record('source',items);record('reference',targets)
    record('report',dict(rows=770,events=2048,links=1024,against=len(pools),max_width=max(map(len,items)),word_count=sum(map(len,items)),names=names,nouns=nouns))
build()
from collections import Counter
from components_ed_v1096 import unit
z=dict(load(1113,'train'));B=load(1113,'bank')['B']
y=load(1144,'train')['target'];rel=read(1144,'classes')['rel']
lex=np.array([w.lower()for s in read(1093,'train_words')for w in s])
idx=np.flatnonzero(y[:,3]==rel.index('cc'))
counts=Counter(lex[idx])
names=sorted(str(k) for k,v in counts.items()if v>=100 and k.isalpha())
u=idx[np.isin(lex[idx],names)]
P=unit(np.einsum('ij,ijk->ik',z['pw'][u].astype('f'),B[z['p'][u]]))
D=unit(np.stack([P[lex[u]==k].mean(0)for k in names]))
top=P@D.T
valid=(np.array(names)[top.argmax(1)]==lex[u])&(top.max(1)>.99)
tick(2)
save('basis',basis=D);record('list',dict(names=names,rows=len(u),tested=int(valid.sum())))

assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
