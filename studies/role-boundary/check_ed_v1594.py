"""V1594. Compile numeric definition centers with all head expressions removed."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from memory_ed_v1605 import Watch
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
    assert sample['peak_private']<1500*2**20 and sample['ram']>=8*2**30
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>82*2**30+512*2**20+14*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==6 and plan['solve_cap']==0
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

# Training-only prototype expansion. Record all exclusions for a separate audit.
# For a given sense use only the descriptive words that remain after removing
# all its alphabetic names (including names that never occurred in training).
from collections import defaultdict
from read_ed_v1102 import unit
from morph_ed_v1094 import propose
import zipfile,re
def build():
    a=dict(load(1571,'audit'));v=read(1096,'roots');idx={w:i for i,w in enumerate(v)}
    model=load(1096,'model');cnt=model['counts']
    V=load(1528,'vectors')['prior'];P=unit(V[:,:96])
    assert len(v)==len(P)==len(cnt)
    grammar=read(1094,'grammar')
    def roots(w):
        r={idx.get(w,-1)}
        for t in ['NNS','VBG','VBN','VBD','VBZ']:
            if (t=='NNS' or t=='VBZ')and not w.endswith('s'):continue
            if t=='VBG' and not w.endswith('ing'):continue
            if t.startswith('V') and t not in ['VBG','VBZ'] and not w.endswith('ed'):continue
            r.add(idx.get(propose(w,t,grammar),-1))
        return sorted(r-{-1})
    label=read(942,'translation');wanted=set(map(int,a['h']))
    keys={};head=defaultdict(set)
    for k,labels in label.items():
        if '%1:'in k and labels[0]in wanted:head[labels[0]].add(k.split('%')[0].lower())
    contexts={};audit={};removed=0
    with zipfile.ZipFile(loc(898,'wordnet31.zip'))as z:
        for row in z.open('wordnet31/index.sense'):
            name,off,*_=row.decode('latin1').split()
            if '%1:'not in name or name not in label:continue
            h=label[name][0]
            if h not in wanted:continue
            assert keys.setdefault(off,h)==h
        tick()
        for j,row in enumerate(z.open('wordnet31/data.noun')):
            if not j%2000:guard()
            if row.startswith(b' '):continue
            pre,gloss=row.decode('latin1').split('|',1)
            raw=pre.split();off=raw[0]
            if off not in keys:continue
            h=keys[off];aliases=head[h].copy()
            for w in raw[4:4+2*int(raw[3],16):2]:
                aliases.update(re.findall('[a-z]+',w.lower()))
            excluded=set(x for w in aliases for x in roots(w))
            words=re.findall('[a-z]{3,}',gloss.lower().split('"')[0])
            active=set()
            for w in words:
                if w in aliases:continue
                forms=roots(w)
                if set(forms)&excluded:
                    removed+=1;continue
                if forms:active.add(idx[w] if w in idx else forms[0])
            contexts[h]=sorted(active)
            audit[h]=sorted(excluded)
    assert set(contexts)==wanted
    for f,h,y in zip(a['f'],a['h'],a['other']):
        assert f in audit[h] and (y<0 or y in audit[h])
    hz,inv=np.unique(a['h'],return_inverse=True);inv=inv.ravel()
    def csr(M):
        o=np.r_[0,np.cumsum([len(M[h])for h in hz])]
        x=np.asarray([x for h in hz for x in M[h]],'i')
        return o,x
    o,x=csr(contexts);off,deny=csr(audit)
    assert not any(set(contexts[h])&set(audit[h])for h in hz)
    tick()
    # Suppress uninformative high-frequency words and retain components common
    # to alternative readings. The choice function later compares all candidates.
    weight=np.clip(np.log(cnt.sum()/np.maximum(cnt,1))-4,0,6).astype('f')
    pool=np.zeros((len(hz),96),'f')
    np.add.at(pool,np.repeat(np.arange(len(hz)),np.diff(o)),P[x]*weight[x,None])
    vec=unit(pool)
    assert np.isfinite(vec).all()
    old=load(1589,'prototype')['neighbor'].any(1);valid=load(1571,'bank')['valid']
    assert (valid&~old).sum()==1183
    live=vec[inv].any(1)
    # Keep compilation-only lookup tables out of the inference artifact.
    save('compiled',gloss=vec[inv])
    save('audit',sense=hz,offsets=o,roots=x,forbidden=deny,limits=off)
    record('support',dict(senses=len(hz),covered=int(vec.any(1).sum()),alt=int(valid.sum()),
        no_natural=int((valid&~old).sum()),recovered=int((valid&~old&live).sum()),
        absent=int((valid&~old&~live).sum()),terms=len(x),blocked_forms=removed))
    record('plan',dict(primary='Frozen V1574 gate plus gloss agreement with non-identical neighbor priors vs same gate alone and permuted glosses. Evaluate all natural and alternate-only. Compare adding only for absent and for all prototypes. Fixed scales. No per-word correction. Check identical spelling and accepted role transfer, independently authored after algorithm design.',factor=6,seed=1594,scope='Static numeric compilation using WordNet 3.1. No strings in the inference prototype.'))
build()
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
