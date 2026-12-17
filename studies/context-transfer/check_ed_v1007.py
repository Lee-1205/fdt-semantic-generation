"""V1007. Independent fixed scoring on four taught and four untaught readings."""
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


A=Path('research/artifacts')
def get(p):return json.loads((A/p).read_bytes())
v=get('ed_v900_dec17/keys.json')['vocab']
w=[v.index(t)for t in 'serve serves served serving'.split()]
senses=get('ed_v998_dec17/audit.json')['serve']
sense={int(t[0]):k for k,t in senses.items()}
groups=['01079961','02714981','01182648','02416751']

groups+=['02676679','02675578','01441318','01097629']
summary={}
for name,n,where in [('test',994,'ed_v993_dec17/test_labels.json'),('fresh',1003,'ed_v1002_dec17/labels.json')]:
    labels=get(where)
    q=dict(np.load(A/('ed_v%d_dec17/scoped.npz'%n)))
    r=dict(np.load(A/('ed_v1006_dec17/'+name+'.npz')))
    site=np.flatnonzero(np.isin(q['x'],w))
    assert np.array_equal(np.searchsorted(q['row'][1:],site,side='right'),np.arange(len(labels)))
    examples=[];report={}
    for i,(pos,l) in enumerate(zip(site,labels)):
        lo,hi=q['ptr'][pos:pos+2];h=q['key'][lo:hi]
        assert len(h)>=16 and senses[l][0] in h
        item=dict(gold=l,site=int(pos),width=int(hi-lo))
        for mode,y in r.items():
            a=y[lo:hi]
            j=a.argmax();guess=sense.get(int(h[j]),'other:'+str(h[j])) if (a==max(a)).sum()==1 else 'tie'
            item[mode]=guess
        examples.append(item)
    for mode in r:
        report[mode]=[sum(t['gold']==s and t[mode]==s for t in examples)for s in groups]
    summary[name]=report
    summary[name+'_false_guided']={mode:sum(t['gold']not in groups[:4]and t[mode]in groups[:4] for t in examples)for mode in r}
    with (root/(name+'.json')).open('x')as f:json.dump(examples,f)
q=dict(np.load(A/'ed_v973_dec17/scoped.npz'))
items=get('ed_v974_dec17/details.json')
scores=dict(np.load(A/'ed_v1006_dec17/new.npz'))
summary['transfer']={}
for mode,val in scores.items():
    exact=[]
    for pair in items:
        both=[]
        for t in pair:
            p=t['site'];lo,hi=q['ptr'][p:p+2]
            h=q['key'][lo:hi];prob=val[lo:hi]
            assert t['gold']in h
            top=h[prob==max(prob)]
            both.append(int(len(top)==1 and top[0]==t['gold']))
        exact.append(both)
    exact=np.array(exact).all(1).reshape(3,6,2,16)
    summary['transfer'][mode]=dict(by_part=exact.sum((1,3)).tolist(),serve=exact[1,2].sum(1).tolist())

with (root/'metrics.json').open('x')as f:json.dump(summary,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
