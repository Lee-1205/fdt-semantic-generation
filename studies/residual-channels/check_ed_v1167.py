"""V1167. Factorial encoder audit. Frozen role predictions; segmented replay only for coordinated sentences. 46 CPU batches, 12 polarity heads and three adjunct projections. Separate original and residual lexical channels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==61 and plan['solve_cap']==0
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

from lexical_ed_v1166 import lookup,boundaries
from residual_ed_v1165 import project
from event_ed_v1115 import states,language
from pool_ed_v1139 import family
from packet_ed_v1150 import packets
from read_ed_v1147 import binding
from order_ed_v1155 import encode_modes,polarity
from model_ed_v1146 import Binding,predict
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)

g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}
B=load(1113,'bank')['B'];code=dict(load(1165,'codes'));M=load(1166,'adjunct')['W']
alias={(w,t):index[k]for w,t,k,n in read(1150,'aliases')}
learn=dict(load(1155,'learned'));classes=read(1144,'classes')['rel']
tree=dict(np.load('runs/ed_v1146_dec17/tree.npz',allow_pickle=False))
calls=0
@torch.inference_mode()
def segment(orig,X,o,tags):
    global calls
    a={k:v.copy()for k,v in orig.items()}
    cut,rows=boundaries(tags,o,g)
    split=np.bincount(rows)[rows]>1
    idx=np.flatnonzero(split&(np.diff(cut)>1));cc=cut[:-1][split&(np.diff(cut)==1)]
    a['logit'][cc]=-100;a['parent'][cc]=-1
    for j in range(0,len(idx),32):
        guard()
        sel=idx[j:j+32];size=np.diff(cut)[sel]
        mask=np.arange(max(size))[None,:]<size[:,None]
        ix=np.concatenate([np.arange(cut[v],cut[v+1])for v in sel])
        data=np.zeros((*mask.shape,337),'f');data[mask]=X[ix]
        m=torch.from_numpy(mask);calls+=1;assert calls<=46
        r=predict(net(torch.from_numpy(data),m),m)
        bias=np.repeat(cut[sel]-o[rows[sel]],size)
        for k,Y in r.items():
            w=Y.numpy();assert np.isfinite(w).all()
            if k=='indices':w=w+bias[:,None,None]
            if k=='parent':w=np.where(w<0,-1,w+bias)
            a[k][ix]=w
    return a,cut,rows
report={}
for name,i,key in [('controlled',1160,'fixed'),('dev',1113,'dev'),('transfer',1121,'held')]:
    guard()
    t=dict(load(i,key));o=t['o'];tags=t['g']
    X=language(states(t,B,guard))
    fields=['indices','scores','logit','parent','rel','pos']
    if name=='controlled':
        lines=read(1157,'source');src=dict(load(1161,'audit'))
        a={k:src[k]for k in fields}
        extra=np.zeros((len(X),192),'f')
        ps=load(1140,'pool')['P'];added={w:i for i,w in enumerate(read(1140,'keys'))}
        for j,w in enumerate(family(lines,tags,g,guard)):
            if w in added and not X[j,:192].any():extra[j]=ps[added[w]]
    else:
        lines=read(1093,'dev_words')if name=='dev'else read(1121,'words')
        a={k:tree[name+'_normal_'+k] for k in fields}
        extra=load(1145,name+'_extra')['p']
    assert np.array_equal(np.diff(o),list(map(len,lines)))
    P=lookup(lines,tags,g,index,code,B,guard)
    assert np.array_equal((P!=0).any(1),(X[:,:192]!=0).any(1))
    b,cut,rows=segment(a,X,o,tags)
    marked=(X[:,:192]@M.T).max(1)>.99
    flat=[w.lower()for s0 in lines for w in s0]
    old=X.copy()
    new=old.copy();new[:,:192]=P
    ids=[(j,alias[w,int(tags[j])]) for j,w in enumerate(flat) if (w,int(tags[j]))in alias and not P[j].any()and not extra[j].any()]
    if ids:
        at,idx=map(np.array,zip(*ids))
        new[at,:192]=project(code['address'][idx],code['mass'][idx],B,guard)
        with load(1096,'model')as f:soft=f['soft'][idx]
        addr=np.argpartition(-soft,23,axis=1)[:,:24];addr.sort(axis=1)
        old[at,:192]=project(addr,np.take_along_axis(soft,addr,1).astype('f2'),B,guard)
    audit={};bundle={}
    for arm,y,bounds in [('plain',a,o),('split',b,cut)]:
        h=binding(y,o);owner=np.repeat(np.arange(len(bounds)-1),np.diff(bounds))
        assert (owner[h[:,1:]]==owner[h[:,2:3]]).all()
        if arm=='plain':
            ref=src['h']if name=='controlled'else load(1148,name)['tree_normal']
            assert np.array_equal(h,ref)
        for attach in [False,True]:
            rel=y['rel'].copy();parent=y['parent'].copy()
            key0=arm+('_adjunct'if attach else '')
            if attach:
                # One frequent adjunct immediately after the predicted direct object.
                # Preserve the original predicted object and protect other event heads.
                core=set(h[:,1:].ravel())
                for s0,sub,v,obj in h:
                    c=obj+1
                    if c>=o[s0+1] or c in core or not marked[c] or v>=obj or owner[c]!=owner[v]:continue
                    parent[c]=v-o[s0];rel[c]=classes.index('obl:unmarked')
            off,k,site=packets(h,o,parent,rel,classes)
            assert np.all(owner[site]==np.repeat(owner[h[:,2]],np.diff(off)))
            neg=polarity(old[site],learn)
            modes=encode_modes(off,k,site,neg)
            if key0=='plain':
                expected=load(1161,'packet')if name=='controlled'else load(1151,name)
                assert np.array_equal(old[site],expected['pack'])and np.array_equal(extra[site],expected['backup'])
            save(name+'_'+key0,kind=k,offset=off,neg=neg,modes=modes)
            audit[key0+'_site']=site;audit[key0+'_h']=h
            bundle[key0]=site
    # Do not export source indices to D.
    # Serialize a dense numeric payload per condition so each is independently readable.
    for arm,ids0 in bundle.items():
        save(name+'_'+arm+'_payload',P=new[ids0],old=old[ids0],backup=extra[ids0])
    save(name+'_audit',o=o,cuts=cut,**audit)
    report[name]=dict(segments=int(len(cut)-1),sentences=int(len(o)-1),split_sentences=int((np.bincount(rows)>1).sum()),aliases=len(ids),components={k:len(v)for k,v in bundle.items()})
assert calls==46 and not torch.cuda.is_initialized()
assert all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('scope',report)


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=61,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
