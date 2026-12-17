"""V1175. Rebind time and nominal arguments on fixed role outputs. Four source panels; each one lexical, one cue and one polarity projection, plus fresh contextual encode. No text returned to decoder."""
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
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==13 and plan['solve_cap']==0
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


from web_ed_v1160 import encode
from event_ed_v1115 import states,language
from lexical_ed_v1166 import lookup
from pool_ed_v1139 import family
from argument_ed_v1175 import adjust
from residual_ed_v1165 import project
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
B=load(1113,'bank')['B'];code=dict(load(1165,'codes'))
alias={(w,t):index[k]for w,t,k,n in read(1150,'aliases')}
learn=dict(load(1155,'learned'));cues=dict(load(1174,'cues'))
with load(1096,'model')as r:bank={k:r[k]for k in ['soft','D','lex','counts']}
summary={}
for name,i,key,gen,wk,enc in [('controlled',1160,'fixed',1157,'source',1167),('fresh',0,'',1170,'source',1171),('dev',1113,'dev',1093,'dev_words',1167),('transfer',1121,'held',1121,'words',1167)]:
    guard()
    lines=read(gen,wk)
    t=dict(load(i,key)) if i else encode(lines,g,bank,index,guard)
    o=t['o'];tags=t['g'];X=language(states(t,B,guard))
    extra=np.zeros((len(X),192),'f')
    ps=load(1140,'pool')['P'];added={w:i for i,w in enumerate(read(1140,'keys'))}
    for j,w in enumerate(family(lines,tags,g,guard)):
        if w in added and not X[j,:192].any():extra[j]=ps[added[w]]
    P=lookup(lines,tags,g,index,code,B,guard)
    old=X.copy();new=old.copy();new[:,:192]=P
    flat=[w.lower()for s0 in lines for w in s0]
    ids=[(j,alias[w,int(tags[j])]) for j,w in enumerate(flat) if (w,int(tags[j]))in alias and not P[j].any()and not extra[j].any()]
    if ids:
        at,idx=map(np.array,zip(*ids))
        new[at,:192]=project(code['address'][idx],code['mass'][idx],B,guard)
        soft=bank['soft'][idx]
        addr=np.argpartition(-soft,23,axis=1)[:,:24];addr.sort(axis=1)
        old[at,:192]=project(addr,np.take_along_axis(soft,addr,1).astype('f2'),B,guard)
    arm=name+'_split_adjunct'
    a=dict(load(enc,name+'_audit'));q=dict(load(enc,arm));bind=a['split_adjunct_h'];site=a['split_adjunct_site']
    with load(enc,arm+'_payload')as prior:
        for k,u in [('old',old),('P',new),('backup',extra)]:
            assert np.array_equal(prior[k],u[site]),(name,k)
    assert np.array_equal(o,a['o'])
    h,at,z,info=adjust(bind,q['offset'],q['kind'],site,new,old,a['cuts'],cues,g,learn,guard)
    save(name+'_packet',**z,P=new[at,:241],backup=extra[at])
    save(name+'_audit',site=at,h=h,o=o,segment=a['cuts'])
    summary[name]=info
    del X,new,extra,old,P
record('change',summary)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=13,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
