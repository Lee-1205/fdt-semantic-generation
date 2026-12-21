"""V1878. Web transfer, finite tense, adjective predicates, single modal and simple determiners"""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1799 import Watch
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
    sample=watch.check()
    assert sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+12*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==50 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+sum(t.nbytes+2048 for t in kw.values())+2**18 < plan['output_mib']*2**20
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
def record(n,j):
    guard()
    assert sum(f.stat().st_size for f in root.rglob('*')if f.is_file())+len(json.dumps(j,allow_nan=False,indent=1).encode())+2**18 < plan['output_mib']*2**20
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
# Numerical extension for short EWT clauses. No source strings, row IDs, or labels.
panel=dict(load(1875,'panel'));z=dict(load(1875,'states'))
opt=dict(load(1875,'options'));markers=dict(load(1875,'function'))
form=load(1875,'words1874')['form'];morph=load(1875,'morph1874')
lex=read(1096,'roots');tags=read(1094,'grammar')['tags']
v=load(1528,'vectors')['prior'];cls=read(1144,'classes')
p=[tags[x]for x in z['g']];r=[cls['rel'][x]for x in panel['F'][:,2:53].argmax(1)]
o=panel['o'];n=len(o)-1
assert all(np.array_equal(o,t['o'])for t in (z,opt,markers))
words='be not have this that those these the a an'.split()
hits=z['P']@v[[lex.index(w)for w in words]].T>.9999
fn=[words[k] if t==1 else '' for k,t in zip(hits.argmax(1),hits.sum(1))]
R=np.zeros((n,9,192),'f');D=np.zeros((n,4,192),'f')
M=np.zeros((n,9),'?');S=np.zeros((n,6),'?');T=np.zeros((n,4),'i')
ok=np.zeros(n,'?')
for j,(l,h) in enumerate(zip(o,o[1:])):
    if j%64==0:tick()
    if not 3<=h-l<=8 or r[l]!='nsubj' or p[l]not in ('NN','NNP','PRP','DT'):continue
    if p[l]=='DT' and fn[l] not in ('this','that'):continue
    R[j,3]=z['res'][l]
    if not R[j,3].any() and p[l]=='NNP' and morph['eligible'][l] and form[l].any():
        R[j,3]=form[l];M[j,3]=True
    if not R[j,3].any():continue
    k=l+1;mode=0
    if p[k]=='MD' and r[k]=='aux':
        mode=1;R[j,1]=z['res'][k];k+=1
    elif p[k]in ('VBZ','VBP') and fn[k]=='have' and r[k]=='aux':
        mode=2;R[j,1]=z['res'][k];k+=1
    if mode and not R[j,1].any():continue
    if k>=h-1:continue
    # Encode auxiliary position so negation applies to the licensed finite head.
    if mode==1 and fn[k]=='not':T[j,2]=1;k+=1
    if k>=h-1:continue
    cop=fn[k]=='be'and r[k]=='cop'
    if mode==2 and (not cop or p[k]!='VBN'):continue
    if mode==1 and p[k]!='VB':continue
    if not mode and p[k]not in ('VBP','VBZ','VBD'):continue
    if not cop and r[k]not in (('root','ccomp')if mode==1 else ('root',)):continue
    R[j,5]=z['res'][k]
    if not R[j,5].any():continue
    T[j,0]=mode
    T[j,1]=int(cop)
    T[j,3]=int(markers['mask'][k,2])
    tense=p[l+1] if mode==2 else p[k]
    S[j,:4]=[tense==tag for tag in ('VBD','VBP','VBZ','VB')]
    k+=1
    if cop and k<h and fn[k]=='not' and not mode:T[j,2]=1;k+=1
    if k>=h:continue
    if k<h-1 and p[k]=='DT'and r[k]=='det' and fn[k]in ('a','an','the','these','those','this','that'):
        R[j,7]=z['res'][k]
        if not R[j,7].any():continue
        k+=1
    if k<h-1 and p[k]=='JJ'and r[k]=='amod':
        D[j,0]=z['res'][k]
        if not D[j,0].any():continue
        k+=1
    if k!=h-1:continue
    if cop:
        if p[k]not in ('JJ','NN') or r[k]!='root':continue
    elif not ((p[k] in ('NN','NNP','PRP') and r[k]=='obj') or
              (p[k]=='DT'and r[k] in ('obj','det') and fn[k]in ('this','that','these','those'))):continue
    R[j,6]=z['res'][k]
    if not R[j,6].any():continue
    ok[j]=True
for a in [R,D,M,S,T]:a[~ok]=0
save('web',roles=R,detail=D,scope=S,names=M,style=T,valid=ok)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
