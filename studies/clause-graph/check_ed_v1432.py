"""V1432. Conservative two-subject conflict resolution. Replay web with the same encoder."""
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
    assert free>105*2**30+32*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==30 and plan['solve_cap']==0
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
def pack_numeric(name,**kw):
    guard()
    # Upper bound on the uncompressed size plus header per attribute before writing.
    assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) + sum(v.nbytes+2048 for v in kw.values()) + 2**18 < plan['output_mib']*2**20
    with (root/(name+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
save=pack_numeric
from grammar_ed_v1187 import encode
from event_ed_v1115 import states
from clause_ed_v1421 import design
from scope_ed_v1415 import build
from residual_ed_v1165 import project
from morph_ed_v1094 import propose
from collections import Counter
infer=build(load,read,guard,tick)
g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k] for k in ('D','soft','counts','lex')}
load_neg=load(1408,'axis')['P'][0]
coef=load(1421,'link')['coef'];codes=dict(load(1165,'codes'))
def packet(name,src,enc,main):
    u=dict(load(enc,name+'_trusted_audit'));a=u if enc==main else dict(load(main,name+'_audit'))
    z=dict(load(main,name+'_semantic'));o=load(enc,name+'_routing')['o']
    base,obs=infer(src,a,z,u,o)
    if name=='probe':
        save(name+'_simple',**base)
    t={k:v.copy() for k,v in base.items()}
    tags=np.asarray(g['tags'])[u['tags']]
    rel=np.asarray(read(1144,'classes')['rel'])[u['rel']]
    words=[s.lower()for row in src for s in row]
    def vec(k,tag=None):
        w=propose(words[k],tag or tags[k],g)
        if w not in index:return np.zeros(192,'f')
        j=index[w]
        return project(codes['address'][[j]],codes['mass'][[j]],bank['D'],guard)[0]
    tick(2)
    U=states(encode(src,g,bank,index,guard,u['tags']),bank['D'],guard)
    ix,F=design(U,g['tags'],guard)
    scores=F@coef
    def score(drop):
        alt=F.copy();alt[:,drop]=0
        return alt@coef
    tick(3)
    logits=np.stack([scores,score(slice(1,385)),score(slice(385,577))],1)
    assert np.isfinite(logits).all()
    sites={k:r for r,k in enumerate(ix)}
    h=obs['h'];m=len(h);sender=np.zeros((m,3,241),'f')
    selected=np.zeros((m,3),bool);rows=np.full((m,3),-1,'i')
    operator=np.zeros((m,2,241),'f')
    bridge=[];join=[];cut=[];moved=[];modal=np.zeros((m,192),'f')
    # A directed dependency to an embedded predicate is a potential barrier
    # to attaching a token after the marker to an earlier noun.
    head=np.repeat(u['o'][:-1],np.diff(u['o']))+u['parent']
    for j,(seg,l,v,r)in enumerate(h):
        if j%128==0:guard()
        b,e=z['offset'][j:j+2];at=a['site'][b:e]
        lo,hi=o[U['s'][v]:U['s'][v]+2]
        if not lo<=l<v<r<hi:continue
        if r+2<hi and tags[r+1]=='WRB' and rel[r+1]=='advmod' and r+1<head[r+1]<hi:
            for d in range(b+3,e):
                if a['site'][d]==head[r+1] and z['kind'][d] in (24,28) and not z['neg'][d]:
                    t['suppress'][d]=True;cut.append([j,d])
        kind=t['kind'][j]
        k=l-(3 if kind==3 else 1)
        if k<lo:continue
        if kind in (3,5):
            # Surface modifiers from before the complement marker are not child modifiers.
            for d in range(b+3,e):
                if a['site'][d]<k and z['kind'][d]==15 and not z['neg'][d]:
                    t['suppress'][d]=True;moved.append([j,d])
            if v==l+2 and tags[l+1]=='MD' and rel[l+1]=='aux' and l+1 not in at and 13 not in z['kind'][b:e]:
                modal[j]=vec(l+1)
        # Link two complete events on either side of a wh-clause boundary.
        if j and tags[k]=='WRB' and rel[k]=='advmod' and head[k]==v and kind==0:
            prev=h[j-1]
            if prev[3]+1==k and prev[1]>=lo and prev[2]<prev[3] and vec(k).any():
                bridge.append([j-1,j]);join.append(vec(k))
                t['suppress'][b+3:e]|=(at[3:]==k)
                continue
        if k not in sites or k<lo+2 or kind not in (0,3,5):continue
        p=k-1;s=p-1
        # A base verb licensed by a finite auxiliary carries the same predicate role.
        # Only accept an affix or negator attached to this governor inside this sentence.
        aux=neg=-1
        if tags[p]=='VB':
            if words[s] in ('not',"n't") and rel[s]=='advmod' and head[s]==p:
                neg=s;s-=1
            if s<=lo or tags[s] not in ('VBD','VBP','VBZ','MD') or rel[s]!='aux' or head[s]!=p:continue
            if tags[s]!='MD' and propose(words[s],tags[s],g)!='do':continue
            aux=s;s-=1
        elif tags[p]not in ('VBD','VBZ','VBP'):continue
        if tags[s]not in ('PRP','NNP','NNPS','NN','NNS'):continue
        if rel[s]!='nsubj' or (rel[k] not in ('mark','advmod')and kind!=3):continue
        if head[s]!=p:
            # Reassign a duplicate nsubj only if there are exactly two competing
            # subjects for a single embedded predicate, and no subject for its
            # immediate finite governor. Never reach across a sentence boundary.
            if not (head[s]==head[l]==v and rel[l]=='nsubj' and rel[v]=='ccomp'
                    and head[v]==p and head[k]==v and rel[p]=='root'
                    and aux>=0 and lo==s and s<aux<p<k<l<v<hi):continue
            subjects=(rel[lo:hi]=='nsubj')
            if np.sum(subjects&(head[lo:hi]==v))!=2 or np.any(subjects&(head[lo:hi]==p)):continue
        if p in h[:,2]:continue
        # No certificate for the parent if an auxiliary or negator would be lost.
        if s>lo and tags[s-1] not in (',',':','CC','-LRB-','.'):continue
        blocks=np.stack([vec(s),vec(p),vec(k)])
        if not blocks.any(1).all():continue
        if aux>=0:
            form=vec(aux)
            if not form.any():continue
            operator[j,0,:192]=form
            operator[j,0,192+int(u['tags'][aux])]=1
            if neg>=0:
                operator[j,1,:192]=load_neg
                operator[j,1,192+g['tags'].index('RB')]=1
        rows[j]=[s,p,k]
        sender[j,:,:192]=blocks
        sender[j,np.arange(3),192+u['tags'][[s,p,k]].astype('i')]=1
        selected[j]=logits[sites[k]]>0
    tick(2)
    sender[~selected[:,0]]=0
    operator[~selected[:,0]]=0
    extra=dict(matrix=operator,sender=sender,enabled=selected[:,0],modal=modal,
               nodes=np.asarray(bridge,'i').reshape(-1,2),V=np.asarray(join,'f').reshape(-1,192))
    save(name+'_scope',**t)
    save(name+'_parent',**extra)
    save(name+'_inspect',**obs,rows=rows,selected=selected,ix=ix,logits=logits,
         cut=np.asarray(cut,'i').reshape(-1,2),moved=np.asarray(moved,'i').reshape(-1,2))
    return dict(aux=int(operator[:,0].any(1).sum()),negative=int(operator[:,1].any(1).sum()),eligible=int((rows[:,0]>=0).sum()),on=selected.sum(0).tolist(),bridge=len(bridge),
                blocked=len(cut),external=len(moved),modal=int(modal.any(1).sum()),candidates=len(ix))
summary={'probe':packet('probe',read(1424,'source'),1425,1425)}
for n,v,f in [('dev',1093,'dev_words'),('transfer',1121,'words')]:
    summary[n]=packet(n,read(v,f),1397,1403)
record('summary',summary)
import torch
assert not torch.cuda.is_initialized()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
