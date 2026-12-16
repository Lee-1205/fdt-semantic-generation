"""V860. Reconstruct all held scores from frozen Kp/Kc and saved V859 readouts, no refitting."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
a=p.parse_args()
root=Path(a.output)
plan=json.loads(Path(a.plan).read_bytes())
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(a.plan).resolve().parent and plan['max_calls']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
from torch.nn import functional as F
guard()
from collections import defaultdict,Counter
read=lambda p:json.loads(Path(p).read_bytes())
def folder(v):return Path('research/artifacts/ed_v%d_dec16'%v)
state=read(folder(859)/'cpu_preflight_owned/final_status.json')
assert state['status']=='STOPPED' and state['exit']['all_owned_processes_gone']
orig=(Path('scripts')/'direction_ed_v859.py').read_bytes()
fixed=(Path('scripts')/'direction_ed_v859_reportfix.py').read_bytes()
assert orig.replace(b'a=p.parse_args()',b'args=p.parse_args()').replace(b'a.output',b'args.output').replace(b'a.plan',b'args.plan')==fixed
compile(fixed,'fixed','exec')
maps=torch.load(folder(859)/'maps.pt',weights_only=True,map_location='cpu')
raw=np.load(folder(859)/'logits.npz')
seq=read(folder(817)/'inputs.json')[2436:3048]+read(folder(823)/'inputs.json')
offsets=np.cumsum([0]+list(map(len,seq)))
assert offsets[-1]==13198
src=np.load(folder(858)/'normal.npz');pair=np.load(folder(858)/'paired.npz')
def get(k):return torch.from_numpy(np.concatenate([src[k][44560:],pair[k]]))
kp,kc,other=get('kp'),get('kc'),get('peer')
z=F.normalize(kp+kc,dim=1)
b=torch.zeros(len(z),512)
for i,(l,r)in enumerate(zip(offsets,offsets[1:])):
    if i%100==0:guard()
    b[l+1:r,:128]=z[l:r-1]
    b[l:r-1,256:384]=z[l+1:r]
    for t in range(2,min(6,r-l)):
        b[l+t:r,128:256]+=z[l:r-t]/t
        b[l:r-t,384:]+=z[l+t:r]/t
for j in [128,384]:b[:,j:j+128]=F.normalize(b[:,j:j+128],dim=1)
gen=torch.Generator().manual_seed(859)
perm=torch.randperm(len(b),generator=gen)
assert torch.equal(torch.randn(128,768,generator=gen),maps['rz'])
assert torch.equal(torch.randn(512,768,generator=gen),maps['rb'])
def getmat(tag):
    if tag in ['persistent','memory','same_anchor_others','both','adjacent']:
        return {'persistent':kp,'memory':kc,'same_anchor_others':other,'both':z,'adjacent':b}[tag],tag
    u=torch.cat([b[:,256:],b[:,:256]],1) if tag.endswith('mirror') else b*0 if tag.endswith('zero') else b[perm] if tag=='permute' else b
    parts=[z,u*.5]
    if tag.startswith('interact'):
        parts.append(F.normalize((z@maps['rz'])*(u@maps['rb']),dim=1))
    return torch.cat(parts,1),'interact' if len(parts)==3 else 'local'
gap={}
for tag in raw.files:
    guard()
    if tag=='V821':out=get('ref')
    else:
        t,key=getmat(tag)
        B,mu,c=maps['fits'][key]
        out=torch.nn.functional.linear(t-mu,B.T,c)
        del t
    gap[tag]=float(np.max(np.abs(raw[tag]-out.numpy())))
    assert gap[tag]<1e-5 and np.array_equal(raw[tag].argmax(1),out.numpy().argmax(1))
g=read(folder(817)/'gold.json')
classes=g['classes']
dd=read(folder(823)/'labels.json')
loc=[];truth=[];novel=[];pairs=[];groups=defaultdict(list)
seen={hit[3] for r in g['rows'][:2436]for hit in r['hits']}
for i,r in enumerate(g['rows'][2436:2920]):
    assert r['ids']==seq[i]
    for u,v,word,l,y in r['hits']:
        if i<436:
            groups[(tuple(seq[i][u:v+1]),y[0])].append((len(loc),r['doc'],y))
            if l not in seen:novel.append(len(loc))
        loc.append(offsets[i]+v)
        truth.append(classes.index(y))
for group in groups.values():
    options=[(i,j) for i,doc,t in group for j,d2,t2 in group if i<j and doc!=d2 and t!=t2]
    if options:pairs.append(min(options))
assert (len(loc),len(novel),len(pairs))==(1166,152,47)
bothix=np.array([[offsets[612+i]+j for j in r[5]]for i,r in enumerate(dd)])
bothgt=np.array([[classes.index(x)for x in r[6]]for r in dd])
for i in range(0,128,2):
    assert Counter(seq[612+i])==Counter(seq[613+i]) and dd[i][6]==dd[i+1][6][::-1]
ref=read(folder(859)/'aggregate.json')
assert set(raw.files)==set(ref['conditions'])
stats={};masks={}
for tag in raw.files:
    p=raw[tag].argmax(1)
    good=p[loc]==truth
    web=good[:1118]
    order=(p[bothix]==bothgt).all(1)
    both=order[::2]&order[1::2]
    r=ref['conditions'][tag]
    assert [sum(web),sum(web[novel]),sum(bool(web[i] and web[j])for i,j in pairs),sum(good[1118:]),sum(order),sum(both),sum(both[::2]),sum(both[1::2])]==[r[k]for k in ('web','unseen','pairs','authored','same_row','both_orders','short','long')]
    assert all(sum(both[j:j+8])==r['byword'][dd[2*j][1]]for j in range(0,64,8))
    masks[tag]=[web,both]
for tag in ['local','zero','adjacent','same_anchor_others','interact','mirror','permute']:
    for anchor in ['V821','both']:
        stats[tag+'-'+anchor]=[[int((u&~v).sum()),int((v&~u).sum())] for u,v in zip(masks[tag],masks[anchor])]
guard()
# Locate opportunities and failures with paired directional margins.
moves={}
for tag in ['V821','both','local','mirror','zero']:
    p=raw[tag][bothix]
    delta=np.take_along_axis(p,bothgt[...,None],2).squeeze(2)-np.take_along_axis(p,bothgt[:,::-1,None],2).squeeze(2)
    moves[tag]=dict(direction=int((delta.sum(1)>0).reshape(-1,2).all(1).sum()),both_truth=int((delta>0).reshape(-1,4).all(1).sum()))
r=dict(stopped_parent=True,independent_recheck=True,rows=len(b),heads=len(gap),gaps=gap,changes=stats,margins=moves)
assert all(sha(f)==v for f,v in plan['files'].items()) and not torch.cuda.is_initialized()
guard()
with (root/'recheck.json').open('x')as f:json.dump(r,f,indent=1)
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(a.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,updates=0,recheck=sha(root/'recheck.json'))))
print('CPU_PREFLIGHT_PASS')
