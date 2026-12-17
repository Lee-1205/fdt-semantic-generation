"""V974. Independent scoring of all 18 words. Match all references after termination."""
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


import re,zipfile
A=Path('research/artifacts')
def get(p):return json.loads((A/p).read_bytes())
truth=get('ed_v972_dec17/labels.json')
raw=get('ed_v972_dec17/sentences.json')
lookup=get('ed_v942_dec17/translation.json')
vocab=get('ed_v900_dec17/keys.json')['vocab']
w2={v:i for i,v in enumerate(vocab)}
names={}
with zipfile.ZipFile(A/'ed_v898_dec17/wordnet31.zip')as z:
    for line in z.open('wordnet31/index.sense'):
        k,offset,*rest=line.decode('latin1').split()
        if k in lookup:
            cl=int(k.split(':')[1])
            names[k.split('%')[0],offset]=(lookup[k][0],14 if cl==3 else cl-4 if cl<=17 else cl-3)
data=np.load(A/'ed_v900_dec17/split.npz')
o=data['offsets'];ids=data['ids']
train={tuple(ids[l:h])for l,h in zip(o[:30894],o[1:30895])}
def tokens(line):return re.findall('[a-z]+|[0-9]+|[^a-z0-9\\s]',line.lower())
overlap=sum(tuple(w2.get(w,1) for w in tokens(s)) in train for s in raw)
assert overlap==0

tag=np.load(A/'ed_v966_dec17/model.npz')['label']
def errors(guess,ref):
    ok=(guess>=0)&(ref>=0)
    same=tag[guess]==tag[ref]
    pos=(tag[guess]>=26)==(tag[ref]>=26)
    return dict(ok=int((ok&(guess==ref)).sum()),pos=int((ok&~pos).sum()),broad=int((ok&pos&~same).sum()),
      fine=int((ok&same&(guess!=ref)).sum()),other=int((~ok).sum()))

r=dict(np.load(A/'ed_v973_dec17/scoped.npz'))
scores=dict(np.load(A/'ed_v973_dec17/scores.npz'))
design=get('ed_v972_dec17/design.json')
assert len(set(raw))==len(truth)==576
def win(m):return np.where(abs(m)<1.e-6,.5,(m>0).astype(float))
scored=[]
for i,(line,t) in enumerate(zip(raw,truth)):
    w=t['target']
    l,h=r['row'][i:i+2]
    assert np.array_equal(r['x'][l:h],[w2.get(v,1)for v in tokens(line)[:-1]])
    loc=l+np.flatnonzero(r['x'][l:h]==w2[w]);assert len(loc)==2
    pair=[names[w,t[u]][0] for u in ('a','b')]
    pos=[int(tag[k]>=26)for k in pair];assert pos==[[0,0],[1,1],[0,1]][i//192]
    res=[]
    for site,offset in zip(loc,[t['first'],t['second']]):
        k=names[w,offset][0];anti=pair[1-pair.index(k)]
        b,e=r['ptr'][site:site+2];key=r['key'][b:e]
        assert k in key and anti in key
        out=dict(word=w,site=int(site),gold=k,other=anti,width=int(e-b))
        for name in design['arms']:
            z=scores[name][b:e];top=key[z==max(z)]
            prefix=tag[top]
            out[name]=[int(top[0]) if len(top)==1 else -1,float((top==k).mean()),
               float((prefix==tag[k]).mean()),float(((prefix>=26)==(tag[k]>=26)).mean()),
               float(z[key==k][0]-z[key==anti][0])]
        res.append(out)
    scored.append(res)
    if not i%32:guard()
stats={}
for group in range(4):
    for repeat in range(2):
        which=[row for j,row in enumerate(scored) if (group==3 or j//192==group) and (j//16)%2==repeat]
        key=(design['groups']+['all'])[group]+('_repeat' if repeat else '_switch')
        stats[key]={}
        for arm in design['arms']:
            M=np.array([[t[arm]for t in row]for row in which])
            gold=np.array([[t['gold'] for t in row]for row in which])
            assert np.all((gold[:,0]==gold[:,1])==repeat)
            both=(M[:,:,1]==1).all(1)
            stats[key][arm]=dict(n=len(M),accuracy=float(M[:,:,1].mean()),binary=float(win(M[:,:,4]).mean()),
                both=int(both.sum()),both_orders=int(both.reshape(-1,2).all(1).sum()),coarse=float(M[:,:,2].mean()),pos=float(M[:,:,3].mean()),
                errors=errors(M[:,:,0].astype(int),gold),per_word=M[:,:,1].reshape(-1,32).mean(1).tolist())
with (root/'metrics.json').open('x')as f:json.dump(stats,f)
with (root/'details.json').open('x')as f:json.dump(scored,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
