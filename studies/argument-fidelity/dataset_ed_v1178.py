import json,hashlib
from pathlib import Path
def load(i,k):return Path('research/artifacts/ed_v%d_dec17'%i)/(k+'.json')
def rd(i,k):return json.loads(load(i,k).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    f=rd(1178,'cpu_preflight_owned/final_status')
    assert f['report']['plan_SHA']==sha(load(1178,'proposal'))and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==0
    assert f['report']['calls']==0 and f['worker_exit_code']==0
    assert all(sha(k)==v for k,v in rd(1178,'proposal')['files'].items())
    w=rd(1178,'source');t=rd(1178,'targets')
    assert len(w)==len(t)==469 and len(set(map(tuple,w)))==413
    sentences={' '.join(s).lower()for s in w}
    assert len(sentences)==413 and not any(' '.join(s).lower()in sentences for i,n in [(1093,'train_words'),(1157,'source'),(1170,'source')]for s in rd(i,n))
    assert sum(map(len,w))==8267 and sum(len(q['events'])for q in t)==1176
    heads=set();objs=set()
    for i,(s,q)in enumerate(zip(w,t)):
        pos=0
        for j,x in enumerate(q['events']):
            attr=x['attributes']
            if j:assert s[pos]=='and';pos+=1
            assert list(attr.values())==list(range(pos,pos+len(attr)))
            assert x['head']==[attr[k]for k in 'SVO']
            assert x['expect']==[s[v].lower()for v in attr.values()]
            if q['variant']=='single':
                heads.add(s[attr['S']].lower());objs.add(s[attr['O']].lower())
            if q['variant'].startswith('chain'):
                assert x['expect']==t[(q['base']*32+j*17)%224]['events'][0]['expect']
            pos+=len(attr)
        assert pos==len(s)-1 and s[-1]in ['.','?']
    assert len(heads)==len(objs)==14 and heads|objs<=set(rd(1096,'roots'))
    seen={w.lower()for i,n in [(1093,'train_words'),(1157,'source'),(1170,'source')]for s in rd(i,n)for w in s}
    assert not (seen&(heads|objs))
    return {k:sha(load(1178,k))for k in ('source','targets','scope')}
