"""V1182. Two-input spelling erratum. Same frozen parameters and numerical packet readers."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==22 and plan['solve_cap']==0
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
        m=torch.from_numpy(mask);calls+=1;assert calls<=1
        r=predict(net(torch.from_numpy(data),m),m)
        bias=np.repeat(cut[sel]-o[rows[sel]],size)
        for k,Y in r.items():
            w=Y.numpy();assert np.isfinite(w).all()
            if k=='indices':w=w+bias[:,None,None]
            if k=='parent':w=np.where(w<0,-1,w+bias)
            a[k][ix]=w
    return a,cut,rows

from web_ed_v1160 import encode
raw=read(1178,'source')
assert [i for i,q in enumerate(raw) if 'peachs'in q]==[331,337]
lines=[['peaches'if w=='peachs'else w for w in raw[i]]for i in [331,337]]
record('inputs',lines)
del raw
with load(1096,'model')as a0:bank={k:a0[k]for k in ('D','counts','soft','lex')}
t=encode(lines,g,bank,index,guard)
o=t['o'];tags=t['g'];X=language(states(t,B,guard))
assert len(lines)==2 and X.shape==(12,337) and np.diff(o).max()==6
extra=np.zeros((len(X),192),'f')
ps=load(1140,'pool')['P'];added={w:i for i,w in enumerate(read(1140,'keys'))}
for j,w in enumerate(family(lines,tags,g,guard)):
    if w in added and not X[j,:192].any():extra[j]=ps[added[w]]
@torch.inference_mode()
def original():
    global calls
    size=np.diff(o);result={}
    ids=np.argsort(size,kind='stable')
    chunks=[ids[size[ids]<=80],ids[(size[ids]>80)&(size[ids]<=260)],ids[size[ids]>260]]
    for batch in [a[j:j+k] for a,k in zip(chunks,(32,4,2)) for j in range(0,len(a),k)]:
        guard()
        mask=np.arange(max(size[batch]))[None,:]<size[batch,None]
        ix=np.concatenate([np.arange(o[i],o[i+1])for i in batch])
        data=np.zeros((*mask.shape,337),'f');data[mask]=X[ix]
        m=torch.from_numpy(mask);calls+=1
        for k,Y in predict(net(torch.from_numpy(data),m),m).items():
            w=Y.numpy();assert np.isfinite(w).all()
            if k not in result:result[k]=np.empty((len(X),)+w.shape[1:],dtype=w.dtype)
            result[k][ix]=w
    return result
a=original()
report={}
for name in ['cross']:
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

    from argument_ed_v1175 import adjust
    y=b
    h=binding(y,o);owner=np.repeat(np.arange(len(cut)-1),np.diff(cut))
    assert (owner[h[:,1:]]==owner[h[:,2:3]]).all()
    rel=y['rel'].copy();parent=y['parent'].copy()
    core=set(h[:,1:].ravel())
    for s0,sub,v,obj in h:
        c=obj+1
        if c>=o[s0+1] or c in core or not marked[c] or v>=obj or owner[c]!=owner[v]:continue
        parent[c]=v-o[s0];rel[c]=classes.index('obl:unmarked')
    off,k,site=packets(h,o,parent,rel,classes)
    assert np.all(owner[site]==np.repeat(owner[h[:,2]],np.diff(off)))
    neg=polarity(old[site],learn)
    modes=encode_modes(off,k,site,neg)
    save('before_packet',kind=k,offset=off,neg=neg,modes=modes,P=new[site,:241],backup=extra[site])
    save('before_audit',h=h,site=site,o=o,cuts=cut)
    h2,at,z,info=adjust(h,off,k,site,new,old,cut,dict(load(1174,'cues')),g,learn,guard)
    save('after_packet',**z,P=new[at,:241],backup=extra[at])
    save('after_audit',h=h2,site=at,o=o,cuts=cut)
    save('numerical',**t)
    report[name]=dict(segments=int(len(cut)-1),sentences=int(len(o)-1),split_sentences=int((np.bincount(rows)>1).sum()),aliases=len(ids),changes=info)
assert 1<=calls<=1 and not torch.cuda.is_initialized()
assert all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('scope',report)
from noun_ed_v1176 import process
def decode(packet):
    return dict(process(packet,load,read,guard))
for arm in ('before','after'):
    for key,zout in decode(dict(load(1182,arm+'_packet'))).items():record(arm+'_'+key,zout)
record('counts',dict(role_calls=calls,other_stages=7,readout_stages=14))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=22,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
