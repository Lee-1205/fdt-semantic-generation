"""V1597. Re-score only saved packets and outputs. No forward calls."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    sample=watch.check()
    assert sample['peak_private']<1500*2**20 and sample['ram']>=10*2**30
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>101*2**30+513*2**20
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_CONTEXT_OUTPUT_20261221_evidence')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


extra={}
def path(i,n):
    p=art(i)/n
    if p not in extra:extra[p]=sha(p)
    return p
def ar(i,n):return dict(np.load(path(i,n+'.npz'),allow_pickle=False))
def ob(i,n):return read(path(i,n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)

def review():
    evidence=read(E/'verified.json')
    for key,digest in evidence['files'].items():assert digest==sha(E/(key+'.json'))
    prev=read(E/'scores.json')
    q=ar(1590,'inspect');z=ar(1573,'states');pk=ar(1590,'packet')
    t=ob(1572,'labels');src=ob(1572,'source')
    idx={(w,b,m):k for k,(w,b,m,_,_)in enumerate(t)}
    comparisons=[]
    for a,(key,b,m,j,_)in enumerate(t):
        if m:continue
        guard()
        c=idx[key,b,1];assert src[c][1:3]==['did','not']
        def aligned(i):
            first,v,obj,det=q['sites'][i]
            l,r=z['o'][i:i+2]
            assert l==first and obj==det+2 and det==v+1 and obj+1<=r<=obj+2
            return np.r_[l,np.arange(v,r)]
        i=aligned(a);k=aligned(c)
        assert len(i)==len(k) and np.array_equal(i[1:]-i[0]+2,k[1:]-k[0])
        def same(name):
            return (z[name][i]==z[name][k]).reshape(len(i),-1).all(1)
        base=same('p')&same('pw')
        assert np.all(pk['style'][a,[0,1,3]]==pk['style'][c,[0,1,3]]) and pk['style'][a,2]==0 and pk['style'][c,2]==1
        same_roles=all(np.array_equal(pk[h][a],pk[h][c])for h in ('scope','roles','detail','names','valid'))
        # The same participial root can be read differently in other sentences.
        # Test equality from the numeric roles and mark any mismatch.
        comparisons.append([base.all(),base[1],base[4],same('res').all(),same_roles,same('C')[4],
            q['alternative'][a,4]!=q['alternative'][c,4],q['alternative'][a,1]!=q['alternative'][c,1],
            q['alternative'][a,3]!=q['alternative'][c,3],
            np.array_equal(q['sites'][a]-i[0],[0,1,4,2]) and np.array_equal(q['sites'][c]-k[0],[0,3,6,4]),
            (i[4]-i[0]<=5)and(k[4]-k[0]>5)])
    M=np.array(comparisons)
    stats=dict(zip(['aligned_prior','verb_prior','object_prior','residual','role_packet','object_Kc','neighbor_changes',
        'Kc_changes','sides_changes','expected_positions','subject_drops'],M.sum(0).tolist()))
    for key,v in [('neighbor',6),('kc',7),('sides',8)]:
        assert stats[['neighbor_changes','Kc_changes','sides_changes'][v-6]]==prev['polarity']['alternative_'+key]['label_swaps']
    stats.update(pairs=len(M),changed_with_identical_prior=int((M[:,6]&M[:,0]).sum()),changed_with_identical_roles=int((M[:,6]&M[:,4]).sum()))
    for path0,digest in extra.items():
        name=path0.as_posix()
        if name in prev['evidence']:assert digest==prev['evidence'][name]
    return stats
result=review()
guard()
write('polarity_evidence',dict(aggregates=result,review=sha(__file__),inputs={k.as_posix():v for k,v in extra.items()}))
print(result)
