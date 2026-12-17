"""V1173. Count channel usage on existing TRAIN positions and check example collision. No model calls."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,'scripts')
def read(p):return json.loads(Path(p).read_bytes().decode('utf-8-sig'))
import numpy as np,collections,os
def art(i):return Path('research/artifacts/ed_v%d_dec17'%i)
def ar(i,k):return dict(np.load(art(i)/(k+'.npz'),allow_pickle=False))
def ob(i,k):return read(art(i)/(k+'.json'))
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
E=Path('../outputs/FDT_RESIDUAL_CHANNELS_20261217_evidence')
def get(k):return read(E/(k+'.json'))
from collections import Counter
from pool_ed_v1139 import family
import shutil,time
start=time.monotonic()
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>110*2**30
q=ar(1113,'train');keys=ob(1096,'roots');index={w:i for i,w in enumerate(keys)}
lex=ar(1165,'codes')
idx=np.array([index.get(w,-1)for w in family(ob(1093,'train_words'),q['g'],ob(1094,'grammar'),guard)])
mask=idx>=0
assert np.array_equal(mask,q['pw'].max(1)>0)
def count(addr,mass):
    use=mass>0
    assert addr.shape==mass.shape and addr.shape[1]==24
    p=np.bincount(addr[use].ravel(),weights=mass[use].astype('d')**2,minlength=1024)
    p=p[p>0];p=p/p.sum()
    return dict(used=int(len(p)),active=int(use.any(1).sum()),slots=int(use.sum()),effective=float(np.exp(-(p*np.log(p)).sum())),top10_share=float(np.sort(p)[-10:].sum()))
usage={k:count(q[k],q[k+'w'])for k in ['p','c']}
usage['residual']=count(lex['address'][idx[mask]],lex['mass'][idx[mask]])
usage['positions']=len(idx)
assert usage['residual']['slots']==138603*24
z0=ar(1160,'fixed')
s1,s2=(slice(*z0['o'][r:r+2])for r in [920,936])
same={k:np.array_equal(z0[k][s1],z0[k][s2])for k in ['p','pw','c','cw','g']}
assert all(same.values())
usage['collision_input']=same
usage['trace_pins']={str(i):hashlib.sha256(Path('research/artifacts/ed_v%d_dec17'%i,k).read_bytes()).hexdigest()for i,k in [(1113,'train.npz'),(1165,'codes.npz'),(1160,'fixed.npz'),(1093,'train_words.json'),(1094,'grammar.json'),(1096,'roots.json')]}
guard()
print(usage)

i=lex['address'][idx[mask]];j=q['p'][mask]
z=np.zeros(25,dtype=int)
for k in range(0,len(i),2048):
    guard()
    r=slice(k,k+2048)
    z+=np.bincount((i[r,:,None]==j[r,None,:]).any(-1).sum(1),minlength=25)
usage['shared_count_hist']=z.tolist()
usage['avg_shared']=float(z@np.arange(25)/z.sum())
usage['unique_nonempty_root_pairs']=int((lex['mass']>0).sum())
guard()
print(usage['avg_shared'],usage['unique_nonempty_root_pairs'])
with (E/'usage.json').open('x') as f:json.dump(usage,f,indent=1)
