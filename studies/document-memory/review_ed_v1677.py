"""Independent evaluation using stored outputs only."""
import sys, os, time, hashlib, json, shutil, zipfile
from pathlib import Path
from memory_ed_v1637 import Watch
w=Watch();w.check(True)
start=time.monotonic()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<45 and shutil.disk_usage('.').free>82*2**30+513*2**20
A=Path('research/artifacts')
E=Path('../outputs/FDT_DOCUMENT_MEMORY_20261221_evidence/')
def art(i):return A/('ed_v%s_dec17'%i)
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(f.read_text('utf-8-sig'))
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
    guard()
    assert sum(p.stat().st_size for p in E.iterdir())+len(b.encode('utf8')) < 2**20
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
def audit():
    jobs=[1642,1643,1645,1646,1647,1648,1650,1652,1653,1655,1656,1657,1658,1659,1661,1662,1663,1664,1665,1667,1668,1670,1671,1672,1673,1674,1675,1676]
    failed=[1650]
    hashes={};reports=[];rows={};total=0;memory=[]
    for i in jobs:
        guard()
        plan=ob(i,'proposal');f=ob(i,'cpu_preflight_owned/final_status');ex=f['exit']
        assert f['actual']['identity_verified'] and f['launches']==1 and ex['all_owned_processes_gone']
        assert ex['proxy_exit_code']==f['worker_exit_code']==int(i in failed)
        assert not any(k.endswith(('labels.json','link_score.json','scoring.json','output.json'))for k in plan['files'])
        if i in (1647,1648,1652,1653,1657,1658,1659,1663,1664,1665,1667,1668,1672,1673,1674,1675,1676):
            assert not any(k.endswith(('source.json','labels.json','audit.npz'))for k in plan['files'])
        if i in (1648,1653,1659,1665,1668,1674,1676):assert not any(k.endswith(('states.npz','memory.npz','inspect.npz','panel.npz')) for k in plan['files'])
        for k,v in plan['files'].items():
            if k not in hashes:hashes[k]=sha(k)
            assert hashes[k]==v
        if i in failed:assert f['status']=='STOPPED'
        else:
            h=f['report'];assert f['status']=='CPU_PREFLIGHT_PASS'and h['plan_SHA']==sha(art(i)/'proposal.json')
            assert h['calls']<=plan['max_calls'] and h['updates']==0 and not h['CUDA_initialized']
            reports.append(h)
        memory.append(f['memory'])
        size=sum(p.stat().st_size for p in art(i).rglob('*')if p.is_file());total+=size
        rows[i]=dict(status=f['status'],size=size,gone=ex['all_owned_processes_gone'],
            files={p.name:sha(p)for p in art(i).iterdir() if p.is_file()},report=f['report'])
    return dict(completed=len(reports),stops=failed,all_gone=True,bytes=total,
        min_available=min(x['min_ram']for x in memory),min_commit=min(x['min_commit']for x in memory),
        max_system_load=max(x['max_load']for x in memory),successful_min_drive=min(h['min_free']for h in reports),
        successful_peak_private=max(h['peak']for h in reports),steps=sum(h['calls'] for h in reports),
        seconds=sum(h['seconds']for h in reports),linear_solves=sum(h['solves'] for h in reports),neural_updates=0),rows,hashes


def compare(ri,di,src=1645):
    s=ob(src,'source');lab=ob(src,'labels');u=ob(ri,'protocol')
    o=ob(di,'output');q=ar(ri,'inspect');keys=ob(1096,'roots')
    b=ar(1571,'audit');words=b['other']
    size=len(s);assert size==u['n']
    assert not any(o['object_removed']) and not any(o['verb_removed'])
    outputs=np.array(o['direct'],object).reshape(-1,size);moved=np.array(o['negate'],object).reshape(-1,size)
    assert len(outputs)==len(u['variants'])
    ids={(i,d,n,a):k for k,(i,d,n,a,_) in enumerate(lab)}
    assert len(ids)==size
    pairs=np.array([ids[i,d,n,1-a]for i,d,n,a,_ in lab])
    flips=np.array([ids[i,d,1-n,a]for i,d,n,a,_ in lab])
    frame=[' '.join(row[-1])for row in s]
    assert all(frame[i]==frame[pairs[i]] for i in range(size))
    assert np.array_equal(q['depth'],[x[1]for x in lab])
    assert np.array_equal(q['group'][pairs],q['group'])
    correct=[{' '.join(s[k][-1][:-1]+[a])for a in y}for k,(*_,y)in enumerate(lab)]
    dist=np.array([t[1]for t in lab]);side=np.array([t[3]for t in lab])
    results={};examples=[]
    for j,name in enumerate(u['variants']):
        rows=outputs[j]
        if j==0:
            choices=frame
        else:
            branch,m=name.split('_',1);t=q[branch][:,u['methods'].index(m)]
            choices=[' '.join(s[k][-1][:-1]+[keys[words[a]]]) if a>=0 and words[a]>=0 else None for k,a in enumerate(t)]
        hit=np.array([a in b for a,b in zip(rows,correct)])
        faithful=np.array([bool(a) and a==b for a,b in zip(rows,choices)])
        neg=np.array([bool(a)and b==' '.join(s[flips[k]][-1][:-1]+[a.split()[-1]]) for k,(a,b)in enumerate(zip(rows,moved[j]))])
        by={}
        for d in sorted(set(dist)):
            z=(dist==d);l=z&(side==0)
            by[int(d)]=dict(n=z.sum(),made=((rows!=None)&z).sum(),hits=(hit&z).sum(),
                both=(hit&hit[pairs]&l).sum(),changed=((rows!=rows[pairs])&l).sum(),
                polarity=((rows!=None)&z&neg).sum(),readout=(faithful&z).sum(),
                head_drift=sum(bool(rows[k])and bool(rows[flips[k]])and rows[k].split()[-1]!=rows[flips[k]].split()[-1]for k in np.flatnonzero(z&np.array([r[2]==0 for r in lab]))))
        if 'local' in name or 'drop_history' in name:assert sum(b['changed'] for b in by.values())==0
        if 65 in by and 'shuffle' not in name:assert by[65]['changed']==0
        results[name]=by
    for i,(g,d,n,a,y)in enumerate(lab):
        if n==0 and a==0:
            examples.append(dict(i=g,d=d,input=frame[i],goal=[y,lab[pairs[i]][-1]],
                outputs={name:[outputs[k,i],outputs[k,pairs[i]]] for k,name in enumerate(u['variants'])}))
    return dict(score=results,examples=examples,removed=len(o['object_removed']),syntax=u['syntax'],known=u['known'])

def speakers(src,enc,reader,decoder):
    s=ob(src,'source');lab=ob(src,'labels');goal=np.array(ob(src,'link_score'))
    phones=ar(enc,'subjects');z=ar(enc,'memory');prev=ar(reader,'inspect');t=ar(reader,'terms')
    sub=ar(reader,'attachment')['positions'][:,0] if reader==1673 else phones['who'];o=z['o']
    assert len(sub)==len(o)-1 and np.all((sub>=o[:-1])&(sub<o[1:]))
    assert all(len(doc)==65 for doc in s)
    size=len(s);assert len(goal)==size
    starts=np.arange(size)*65
    chosen=prev['selected']-starts[:,None]
    assert np.array_equal(prev['actors'],sub)
    ids={(i,n,a):k for k,(i,_,n,a,_)in enumerate(lab)}
    pairs=np.array([ids[i,n,1-a] for i,d,n,a,y in lab])
    assert len(ids)==len(s)
    for x,j in enumerate(pairs):
        d=s[x];b=s[j]
        assert Counter(sum(d,[]))==Counter(sum(b,[]))
        assert d[-1]==b[-1] and all(d[k]==b[k]for k in range(1,63))
        h=goal[x,0];k=goal[x,1]
        j=d[h].index('that')-2
        assert all([u for u in range(len(d[r]))if d[r][u]!=b[r][u]]==[j] for r in [0,63])
        assert d[h][j]==d[-1][0]!=d[k][j]
    res=compare(reader,decoder,src)
    out=np.array(ob(decoder,'output')['direct'],object).reshape(-1,size)
    methods=ob(reader,'protocol')['variants']
    pred=chosen[:,0]==goal[:,0]
    score={}
    for i,name in enumerate(methods):
        hits=np.array([out[i,k]in [' '.join(s[k][-1][:-1]+[a]) for a in y]for k,(*_,y)in enumerate(lab)])
        score[name]=dict(far=hits[goal[:,0]==0].sum(),near=hits[goal[:,0]==63].sum(),
            right_link=(hits&pred).sum(),wrong_link=(hits&~pred).sum(),all_variants=sum(all(hits[k] for k,r in enumerate(lab) if r[0]//4==w)for w in range(size//16)))
    af=t['affinity'].reshape(size,64)
    assert np.array_equal(np.argmax(af,1),chosen[:,0])
    prefix=np.array([r[0]//2%2 for r in lab])
    speaker=np.array([d[h].index('that')-2 for d,(h,_) in zip(s,goal)])
    addressed=goal[:,0]+starts
    matched=sub[addressed]==o[addressed]+speaker
    return dict(subject_correct=matched.sum(),prefixed=pred[prefix==1].sum(),unprefixed=pred[prefix==0].sum(),eligible=size,correct=pred.sum(),runner=(chosen[:,1]==goal[:,1]).sum(),far=pred[goal[:,0]==0].sum(),near=pred[goal[:,0]==63].sum(),
        unique_subjects=len({d[-1][0]for d in s}),ties=(np.diff(np.sort(af,axis=1)[:,-2:],axis=1)==0).sum(),
        subject_first=(sub[z['last']]==o[z['last']]).sum(),
        nscenes=len(s)//16,score=score,output=res)

cpu,rows,hashes=audit()
for name in ('verified_all','decision','decision2'):
    previous=read(E/(name+'.json'))
    for k,v in previous['files'].items():assert sha(E/(k+'.json'))==v
x=ob(1670,'source')
for a in [0,-1]:
    prev={d[-1][a]for i in [1645,1655,1661]for d in ob(i,'source')}
    assert not prev & {d[-1][a]for d in x}
assert all(sha('scripts/role_ed_v1661.py') in ob(i,'proposal')['files'].values() for i in [1664,1667,1673,1675])
role={}
for name,reader in [('old',1675),('linked',1673)]:
    r=speakers(1670,1671,reader,reader+1)
    print({k:v for k,v in r.items()if k not in ('score','output')})
    for k in ['original','full_speaker','alternative_peak','alternative_speaker','alternative_other','alternative_recent','alternative_speaker_kc','alternative_speaker_gloss']:
        print(k,r['output']['score'][k][64],r['score'][k])
    role[name]=r
write('future',role)
write('complete_inputs',dict(jobs=rows,verified_inputs=hashes,scoring={str(k):v for k,v in extra.items()}))
write('summary',dict(script=sha(__file__),files={k:sha(E/(k+'.json'))for k in ('verified_all','decision','decision2','future','complete_inputs')},cpu=cpu))
print(cpu)
