"""V960. Post-hoc decoder-free evaluation of frozen membership evidence. Read both independent outputs before ground truth."""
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
variants=[dict(np.load(A/('ed_v'+k+'_dec17/scoped.npz')))for k in ('956','959')]
def get(p):return json.loads((A/p).read_bytes())
truth=get('ed_v954_dec17/labels.json')
raw=get('ed_v954_dec17/sentences.json')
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

summary={}
def win(m):return np.where(abs(m)<1.e-6,.5,(m>0).astype(float))
for number,r in enumerate(variants):
    guard()
    mode=['switch','repeat'][number]
    scores=dict(np.load(A/('ed_v959_dec17/diagnostic%d.npz'%number)))
    assert np.allclose(scores['p0'],r['no_prior'],atol=1.e-6)
    text=get('ed_v958_dec17/sentences.json')if number else raw
    assert len(text)==len(set(text))==192
    assert not sum(tuple(w2.get(w,1)for w in tokens(s))in train for s in text)
    results={}
    for arm,prob in scores.items():
        rows=[]
        for i,line in enumerate(text):
            gt=truth[i//16];w=gt['target']
            pair=[names[w,gt[k]][0]for k in ['a','b']]
            lo,hi=r['row'][i:i+2]; x=r['x'][lo:hi]
            assert np.array_equal(x,[w2.get(v,1)for v in tokens(line)[:-1]])
            got=np.flatnonzero(x==w2[w])+lo
            assert len(got)==2
            ans=[]
            for ordinal,j in enumerate(got):
                l,h=r['ptr'][j:j+2]
                dec=prob[l:h];key=r['key'][l:h]
                good=(i//8)%2 if number else (i+ordinal)%2
                gold=pair[good];bad=pair[1-good]
                pref=float(dec[key==gold][0]-dec[key==bad][0])
                top=key[dec==dec.max()]
                ans.append([gold,int(top[0])if len(top)==1 else -1,float((top==gold).mean()),pref])
            rows.append(ans)
        m=np.array(rows)
        eq=m[:,0,1]==m[:,1,1]
        ret=(m[:,:,1]>=0).all(1)
        both=(m[:,:,2]==1).all(1)
        gold=m[:,:,0]
        pairhit=np.isin(m[:,:,1],list(set(m[:,:,0].flatten())))
        results[arm]=dict(positions=int(m[:,:,2].size),accuracy=float(m[:,:,2].mean()),binary=float(win(m[:,:,3]).mean()),
            repeated_winner=int((eq&ret).sum()),undecided=int((~ret).sum()),both=int(both.sum()),
            both_orders=int(both.reshape(-1,2).all(1).sum()),all_joins=int(both.reshape(-1,8).all(1).sum()),
            meaning_switch=int(((~eq)&ret).sum()),per_word=m[:,:,2].reshape(12,-1).mean(1).tolist())
        with (root/(mode+'_'+arm+'.json')).open('x')as f:json.dump(rows,f)
    summary[mode]=results
with (root/'metrics.json').open('x')as f:json.dump(summary,f,indent=1)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
