"""V1154. Post-run independent score and audit. No inference. Run only once in the local research root."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_ENGLISH_BINDING_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

from collections import Counter,defaultdict
def save(n,val):
    with (E/(n+'.json')).open('x',encoding='utf8')as f:json.dump(val,f,allow_nan=False,indent=1)
assert sha(E/'clauses.json')=='e1b5e5145c955941ac99a4e915f0a7eec94ddd375d5118092dbd0597b7e37ed7'
u={}
for nn,kk in ((1113,'train'),(1113,'dev'),(1121,'held')):
    guard()
    z=ar(nn,kk)
    u[kk]={}
    for k in ['p','c']:
        val=z[k+'w'].astype('f');counts=(val>0).sum(1)
        sums=np.bincount(z[k].ravel(),weights=(val**2).ravel(),minlength=1024)
        dens=sums/sums.sum();dens=dens[dens>0]
        u[kk][k]=dict(active=len(dens),positions=len(counts),populated=int((counts>0).sum()),mean=float(counts.mean()),maximum=int(counts.max()),effective=float(np.exp(-(dens*np.log(dens)).sum())))
raw=read(E/'local_clauses.json')
patterns=defaultdict(Counter);orders=defaultdict(set);tot=Counter();cases=[]
for name in ['dev','transfer']:
    guard()
    values=ob(1152,name);a=ar(1151,name);site=ar(1151,name+'_audit')['site']
    pred=ar(1148,name)['tree_normal'];ind={int(v):j for j,v in enumerate(pred[:,2])}
    tokens=ob(1093,'dev_words')if name=='dev'else ob(1121,'words')
    ref=ar(1113,'dev') if name=='dev'else ar(1121,'held')
    for x in raw[name]:
        if not x['same_roles']or not x['structure']:continue
        s,sub,v,obj=x['event'];j=ind[v]
        l,r=a['offset'][j:j+2];key=tuple(a['kind'][l:r].tolist())
        target=tuple(np.argsort(site[l:r]).tolist());given=tuple(values['normal']['order'][j])
        assert (given==target)==x['order']
        patterns[key][target]+=1;orders[key].add(given)
        if any(13<=k<=14 for k in key):
            inv=any(site[l+h]<sub for h,k in enumerate(key)if k in (13,14))
            tot['aux']+=1;tot['inverted']+=inv;tot['inverted_right']+=inv and x['order']
        if name=='transfer'and s==160:
            assert values['normal']['out'][j]=='paul called me today'and values['exchange']['out'][j]=='paul called me yesterday'
            kk=values['perm'][int(l)+3];assert a['kind'][kk]==a['kind'][l+3]==18
            f=ar(1096,'model')
            assert np.array_equal(f['soft'][ob(1096,'roots').index('call')][ref['p'][v]].astype('f2'),ref['pw'][v])
            assert ob(1094,'grammar')['tags'][ref['g'][v]]=='VBD'
            for ch in ['p','c']:
                top=np.argsort(-ref[ch+'w'][v])[:3]
                cases.append([ch,ref[ch][v,top].tolist(),ref[ch+'w'][v,top].tolist()])
assert len(cases)==2
assert all(len(s)==1 for s in orders.values())
n=sum(sum(x.values())for x in patterns.values())
best=sum(max(x.values())for x in patterns.values())
correct=sum(x[next(iter(orders[k]))]for k,x in patterns.items())
assert n==697 and correct==n-119
tot.update(dict(count=n,types=len(patterns),conflicting=sum(len(x)>1 for x in patterns.values()),upper=best,unavoidable=n-best,realized=correct))
focus=(0,1,2,13)
agg=dict(usage=u,order=dict(tot),aux_only=[[list(k),v]for k,v in patterns[focus].items()])
print(agg,cases)
save('factorization',agg);save('local_channel_example',cases)