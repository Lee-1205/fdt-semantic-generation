"""Independent, post-fit, no model execution."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

import zipfile,re,collections
from collections import Counter,defaultdict
N=Path('research/artifacts/ed_v900_dec17')
A=Path('research/artifacts/ed_v914_dec17')
U=Path('research/artifacts/ed_v913_dec17')
def get(f):return json.loads(f.read_bytes())
d=get(N/'keys.json');vocab=d['vocab']
t=get(N/'scoring.json')['test']
z=np.load(N/'split.npz');o=z['offsets']
I=z['ids'];lab=z['labels'];tr=np.flatnonzero(lab>=0)
def collect():
    z=zipfile.ZipFile('research/artifacts/ed_v898_dec17/semcor.zip')
    arr={}
    for i in sorted({v[2]for v in t}):
        guard();fn=d['documents'][i]
        assert int(hashlib.sha256(('899:'+fn).encode()).hexdigest(),16)%5==0
        text=z.read(fn).decode('latin1')
        for j,s in enumerate(re.findall(r'<s\s[^>]+>(.*?)</s>',text,re.S)):
            arr[i,j]=s
    out=[];omit=0
    for a,(tokens,ys,i,j)in enumerate(t):
        xx=[];labels={}
        for attr,x in re.findall(r'<(?:wf|punc)([^>]*)>([^<]*)</(?:wf|punc)>',arr[i,j]):
            attrs=dict(re.findall('([a-z]+)="([^"]*)"',attr));h=attrs.get('lexsn','')
            if h and ';'not in h and attrs.get('lemma'):labels[len(xx)]=(attrs['lemma'],h)
            xx+=re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',x.lower().replace('_',' '))
        assert xx==tokens
        for b,c in ys:
            if b not in labels:omit+=1;continue
            lemma,sn=labels[b]
            out.append((int(o[32229+a]+b-o[30894]),i,tokens[b],c,lemma,sn))
    return out,omit
rows,omit=collect()
assert len(rows)+omit==28375
guard()
index=np.array([r[0]for r in rows])

import torch
torch.set_num_threads(2)
from model_ed_v925 import Sense
D=Path('runs/ed_v925b_dec17')
R=get(D/'result.json');F=get(D/'final_status.json');P=get(D/'plan.json')
L=json.loads((D/'root_terminal_native.json').read_text('utf-8-sig'))
assert F['exit']['all_owned_processes_gone']and F['actual']['identity_verified'] and not L['remaining'] and len(L['seen'])==4
assert L['ownerExit']==F['exit_code']==0 and F['launches']==1 and R['plan_SHA']==L['sha']==sha(D/'plan.json')
assert R['calls']==dict(train=1536,infer=1218,probe=0,control=0)and R['initial'][0]==R['initial'][1]
for f,h in P['files'].items():guard();assert sha(f)==h
Q=Path('research/artifacts/ed_v923_dec17')
order=np.load(Q/'schedule.npz')['triples']
audit=get(Q/'train_audit.json')
train=audit['used'];tw={vocab[q[3]]for q in train};tl={q[5]for q in train}
raw={vocab[q]for q in np.unique(I[:o[30894]])}
assert not {i[1]for i in rows}.intersection(audit['docs'])
T=np.load('research/artifacts/ed_v915b_dec17/contrasts.npz')
assert np.array_equal(T['index'],index)
a,b,c=T['triples'].T
for i,j,k in zip(a,b,c):
    u,v,w=[rows[l]for l in (i,j,k)]
    assert len({u[1],v[1],w[1]})==3 and u[2:5]==v[2:5]==w[2:5] and u[-1]==v[-1]!=w[-1]
forms=np.array([rows[i][2]for i in a])
lemmas=np.array([rows[i][4]for i in a])
reserved=np.array([int(hashlib.sha256(('sense923:'+s).encode()).hexdigest(),16)%5==0 for s in lemmas])
seen=np.isin(forms,list(tw))
assert not seen[reserved].any()
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-7)
def margin(x):return (x[a]*x[b]).sum(1)-(x[a]*x[c]).sum(1)
K=unit(np.load(U/'unlabeled.npz')['features'][index,64:224].astype('f'))
topic=unit(np.load('research/artifacts/ed_v916_dec17/natural_context.npy',mmap_mode='r')[index].astype('f'))
delta={'kc':margin(K),'topic':margin(topic)}
delta['prior_mix']=.64*delta['kc']+.36*delta['topic']
states={}
for file,h in R['exports'].items():
    guard();f=D/file;assert f.parent==D and sha(f)==h
    if file.endswith('.npy'):
        x=np.load(f,mmap_mode='r')
        assert x.shape==(177907,64) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1.e-5)
        delta[f.stem]=margin(x[index])
        continue
    chk=torch.load(f,weights_only=True,map_location='cpu')
    arm=chk['arm'];net=Sense(arm);net.load_state_dict(chk['model'])
    step=chk['step'];hist=chk['history']
    assert chk['cursor']==step==len(hist) and chk['rows']==step//128*32660*3 and chk['epoch']==step//128
    assert chk['plan']==R['plan_SHA']and chk['frozen']==R['frozen']and np.array_equal(chk['order'].numpy(),order)
    assert chk['completed']==step+(768 if arm=='sets' else 0) and chk['accum']==0 and chk['gpu'].numel()>0 and chk['cpu'].numel()>0
    assert chk['python']and chk['numpy']and chk['scaler'] is None and chk['dtype']=='fp32'
    assert {q for g in chk['ownership'] for q in g}==set(dict(net.named_parameters()))
    assert all(p.isfinite().all() for p in net.parameters())
    opt=chk['optimizer']['state']
    for st in opt.values():
        assert st['step'].item()==step and all(v.isfinite().all()for v in st.values())
    assert np.allclose(np.mean(np.array(hist).reshape(-1,128,6),axis=1),R['arms'][arm]['mean_losses'][:step//128])
    states[f.stem]=[dict(train=sum(v[3]for v in hist[j:j+128])/32660,loss=sum(v[0]*v[4]for v in hist[j:j+128])/32660) for j in range(0,step,128)]
assert len(states)==4 and len(delta)==10
wins={k:np.where(abs(v)<=1.e-6,.5,(v>0).astype(float)) for k,v in delta.items()}
def stats(mask):
    vocab_ids,ix,count=np.unique(forms[mask],return_inverse=True,return_counts=True)
    n=len(vocab_ids)
    if not n:return dict(n=0)
    def avg(x):return np.bincount(ix.flatten(),weights=x[mask])/count
    macro={k:avg(v)for k,v in wins.items()}
    rg=np.random.default_rng(926)
    ids=rg.integers(n,size=(3000,n))
    ci={}
    for l,r in [('sets_768_normal',q)for q in ('kc','prior_mix','continuous_768_normal','sets_768_no_sets','sets_768_no_topic','sets_768_rotate','sets_128_normal')]+[('continuous_768_normal','kc')]:
        diff=macro[l]-macro[r];ci[l+' vs '+r]=[float(diff.mean()),*np.quantile(diff[ids].mean(1),[.025,.975]).tolist(),int((diff>0).sum()),int((diff<0).sum())]
    return dict(n=int(mask.sum()),words=n,metrics={k:[float(macro[k].mean()),float(v[mask].mean()),float(delta[k][mask].mean())]for k,v in wins.items()},diff=ci)
groups={'all':seen|~seen,'train_spelling':seen,'reserved':reserved,'new_both':~seen&~np.isin(lemmas,list(tl)),'unseen_v900_surface':~np.isin(forms,list(raw))}
score={}
for k,mask in groups.items():guard();score[k]=stats(mask)
with (root/'metrics.json').open('x')as f:json.dump(dict(states=states,score=score),f,indent=1)
with (root/'margins.npz').open('xb')as f:np.savez(f,**delta,**groups)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
