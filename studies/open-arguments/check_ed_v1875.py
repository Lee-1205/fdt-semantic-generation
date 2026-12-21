"""V1875. Natural sentences, no role labels. Fixed form and contextual parameters"""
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
    assert free>82*2**30+512*2**20+88*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==130 and plan['solve_cap']==0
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
from event_ed_v1115 import states,language
from model_ed_v1146 import Binding
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)


@torch.inference_mode()
def capture(name,z,mode='full'):
    tick()
    U=states(z,load(1113,'bank')['B'],guard)
    if mode=='no_context':U['C'][:]=0
    if mode=='no_prior':U['P'][:]=0
    X=language(U);o=U['o'];L=np.diff(o);N=len(X);J=np.r_[0,np.cumsum(L.astype('i8')**2)]
    assert L.max()<=200 and N==o[-1] and X.shape==(N,337)
    F=np.full((N,70),np.nan,'f2');A=np.full((J[-1],3),np.nan,'f2')
    hidden=np.empty((N,160),'f')
    order=L.argsort(kind='stable')
    for a in range(0,len(L),64):
        tick();i=order[a:a+64];n=max(int(L[i].max()),2);b=len(i)
        idx=o[i,None]+np.arange(n)
        m=idx<o[i+1,None];flat=idx[m]
        y=np.zeros((b,n,337),'f');y[m]=X[flat]
        e,r,h,d,pos=net(torch.from_numpy(y),torch.from_numpy(m))
        hidden[flat]=cached.pop().numpy()[m]
        h=h.softmax(-1);r=r.softmax(-1)
        t=torch.cat([e[:,:,None],h[:,:,:1],d.softmax(-1),pos.softmax(-1)],-1)
        F[flat]=t.numpy()[m]
        mn=m[:,:,None]&m[:,None,:]
        addr=J[i,None,None]+L[i,None,None]*np.arange(n)[None,:,None]+np.arange(n)
        A[addr[mn]]=torch.cat([h[:,:,1:,None],r.permute(0,2,3,1)],-1).numpy()[mn]
    assert np.isfinite(F).all() and np.isfinite(A).all() and np.allclose(F[:,2:53].astype('f').sum(1),1,atol=.001)
    save(name,hidden=hidden,o=o,g=z['g'],J=J,A=A,F=F)
    return dict(rows=len(L),tokens=N,pairs=int(J[-1]),batches=(len(L)+63)//64)
stats={}


from web_ed_v1113 import encode
from link_ed_v1463 import Evidence,design,route
from lexical_ed_v1166 import lookup
index={w:i for i,w in enumerate(read(1096,'roots'))}
g=read(1094,'grammar')
with load(1096,'model')as model:q={k:model[k] for k in ('D','soft','counts','lex')}
cls=read(1144,'classes')
source=read(1874,'source');lines=source['sentences'];tick()
assert len(lines)<=1600 and max(map(len,lines))<=20
z=encode(lines,g,q,index,guard);del q;guard()
cached=[]
hook=net.norm.register_forward_hook(lambda m,x,y:cached.append(y.detach().cpu()))
stats['panel']=capture('panel',z)
hook.remove()
assert not cached
a=Evidence(dict(np.load(root/'panel.npz',allow_pickle=False)),cls)
B=load(1113,'bank')['B'];U=states(z,B,guard);tick()
res=lookup(lines,z['g'],g,index,dict(load(1165,'codes')),B,guard)
save('states',P=U['P'],C=U['C'],res=res,o=z['o'],g=z['g'],p=z['p'],pw=z['pw'])


assert not torch.cuda.is_initialized() and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('report',stats)
# Preserve ambiguity. Construct three possible fuzzy readings at every position.
# Grammatical function features have no content IDs, and none receive row labels.
from morph_ed_v1094 import propose
from joint_ed_v1612 import corroborate
g=read(1094,'grammar')
lex=read(1096,'roots');idx={w:i for i,w in enumerate(lex)}
V=load(1528,'vectors')
source=read(1874,'source');lines=source['sentences']
tokens=[w.lower() for s in lines for w in s]
n=len(tokens)
idxs=np.full((n,3),-1,'i')
op=np.zeros((n,6),bool)
for i,w in enumerate(tokens):
    if i%512==0:tick()
    base=propose(w,'VBD',g);plural=propose(w,'NNS',g)
    # Only allow a verbal alternative if the form has independent past evidence.
    known=(w+'|VBD' in g['forms'] or w+'|v' in g['irregular'] or
           w.endswith('ed') and ('v' in g['known'].get(base,[]) or w+'|VBN' in g['forms']))
    inflected=w.endswith('s') and plural!=w and 'n' in g['known'].get(plural,[])
    idxs[i]=[idx.get(w,-1),idx.get(base,-1) if known else -1,idx.get(plural,-1) if inflected else -1]
    op[i]=[w in {'never','neither','nor','no','without','not'}, w in {'or','and','but','that','if','when'},
           w in {'may','might','can','could','will','should','must','would','shall'},w=='not',
           w in {'one','a','an'},w in {'two','three','four','five','six','seven','eight','nine','ten','many','several'}]
# No raw word, index, length fingerprint or sense category in numeric output.
arrays={}
for name in ['prior','residual','membership','weight']:
    values=V[name][idxs].copy();values[idxs<0]=0
    arrays[name]=values
save('options',strong=np.array([corroborate(g,w) for w in tokens],bool),**arrays,op=op,o=np.r_[0,np.cumsum(list(map(len,lines)))])
record('protocol',dict(options=['uninflected','past','plural'],rows=len(lines),sites=n,unmasked=list(map(int,(idxs>=0).sum(0)))))
mask=np.asarray([[q==w for w in ('by','was','were','did')] for q in tokens],bool)
assert (mask.sum(1)<=1).all()
save('function',mask=mask,o=z['o'])

save('documents',o=np.r_[0,np.cumsum(list(map(len,source['docs'])))],s=np.array(sum(source['docs'],[]),'i'),q=np.array(source['queries'],'i'))

from form_ed_v1831 import allowed,embed,sequences,decode
e=dict(load(1831,'encoder'));d=dict(load(1831,'decoder'))
def stable(x):
    # Row-independent accumulation in double precision. No fitted parameter changes.
    u=embed(sequences(x),e['code']).astype('d').reshape(len(x),192)
    H=np.einsum('ij,jk->ik',u,e['mix'].astype('d'),optimize=False)
    H/=np.sqrt(np.sum(H*H,axis=1,keepdims=True))
    return H.astype('f2')
v=set(read(1096,'roots'))
ix=np.array([k for k,w in enumerate(tokens)if allowed(w) and w not in v])
form=np.zeros((len(tokens),192),'f2')
for start1 in range(0,len(ix),256):
    tick()
    batch=ix[start1:start1+256]
    form[batch]=stable([tokens[k]for k in batch])
save('words1874',form=form,o=z['o'])
from nominal_ed_v1835 import predict
W=load(1835,'weights')['W']
ix=np.flatnonzero(form.any(1)&~U['P'].any(1))
X=np.zeros((len(tokens),7),'f')
tick()
F=dict(U,g=z['g'])
X[ix]=np.column_stack([predict(F,ix,W),predict(F,ix,W[:,0],no_c=True),predict(F,ix,W[:,0],no_p=True)])
save('scores1874',vote=X)

from constraints_ed_v1846 import licensed
g=read(1094,'grammar')
vocab=set(read(1096,'roots'))
def viable(w):
    if licensed(w,g):return True
    if not (len(w)>=3 and w.isascii() and w.isalpha() and w.endswith('ly')):return False
    # Productive adjective derivation needs a stem. Include y -> i and -le -> -ly.
    b=w[:-2]
    stem={b,b+'le'}
    if b.endswith('i'):stem.add(b[:-1]+'y')
    def productive(b):
        seen=g['seen'].get(b)
        if not seen:return True
        noun=sum(seen[g['tags'].index(t)] for t in ('NNP','NNPS'))
        return noun<sum(seen)
    return not any(productive(b) for b in stem & vocab)
def morphology(src):
    tick()
    w=[x.lower()for row in read(src,'source')['sentences']for x in row]
    def has(t,tag):
        return t+'|'+tag in g['forms'] or (t.endswith('ed') and t+'|v'in g['irregular'])
    save('morph'+str(src),eligible=np.array([viable(x)for x in w]),
        tense=np.array([[has(x,k)for k in ('VBD','VBN')] for x in w]))
morphology(1874)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
