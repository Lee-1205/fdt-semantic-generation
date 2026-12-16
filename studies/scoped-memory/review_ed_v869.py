"""V869. Re-score saved V856-868 experiments from frozen traces. No optimization or model calls."""
import json,sys,time,shutil,hashlib
import numpy as np
from pathlib import Path
from collections import Counter,defaultdict
from ed_memory_v576 import Watch
w=Watch();w.check(True)
clock=time.monotonic()
def guard():
    w.check()
    assert __debug__ and shutil.disk_usage('.').free>110*2**30 and time.monotonic()-clock<90
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def a(v):return Path("research/artifacts/ed_v%d_dec16"%v)
guard()
output=Path('../outputs/FDT_SCOPED_MEMORY_20261216_evidence')
assert not output.exists()
report={}
plans={}
for v in range(856,869):
    guard()
    d=a(v)
    term=read(d/'cpu_preflight_owned/final_status.json')
    assert term['exit']['all_owned_processes_gone']
    ph=sha(d/'proposal.json')
    if v in (859,867):
        assert term['status']=='STOPPED' and term['report'] is None
    else:
        x=term['report']
        assert term['status']=='CPU_PREFLIGHT_PASS' and ph==x['plan_SHA'] and x['updates']==0 and not x['CUDA_initialized']
        for field,file in [('audit','audit.json'),('logits','logits.npz'),('pred','pred.npz'),('summary','aggregate.json'),('recheck','recheck.json'),('gate','eligibility.pt')]:
            if field in x:assert x[field]==sha(d/file)
        for k,h0 in x.get('outputs',{}).items():assert sha(d/(k+'.npz'))==h0
    plans[v]=[term['status'],ph]
for j,name,digest in [
(817,'gold','87a1901a80172bd2c55631a19efdabdf2fbd8722e8dd184daf9ba64722f58e51'),
(823,'labels','9b4d7ae7205892777775a69c2350eaf4f42225a7fd2c101511abe375bd0359e4'),
(839,'score','6584e8b1482e0e49a12aaad2ef7e1ff790c66de093ae41e6662f4f61f1823dfd'),
(842,'score','de8afebd345dac9b1abd4742e281f613f07400062bd5430ea348075b64977e7e'),
(850,'score','42fe8d10be6f43e59bc2791ccb31fc04e5e3f592a6ad553b66d60e6f49daf29d')]:
    assert sha(a(j)/(name+'.json'))==digest
for j in [860,864,865,866,868]:
    for filename,digest in read(a(j)/'proposal.json')['files'].items():
        guard()
        assert sha(filename)==digest,filename
report['plans']=plans
report['mixing']=read(a(856)/'audit.json')
data=read(a(857)/'aggregate.json')
cv=Counter()
for k in range(5):cv.update(data['fold'+str(k)]['correct'])
report['nouns']=dict(cv605=cv,dev48=data['dev'])
report['peer']=read(a(859)/'aggregate.json')
report['recheck']=read(a(860)/'recheck.json')
report['contrast']=read(a(861)/'aggregate.json')
import itertools,collections,numpy as np
def a(v):return Path("research/artifacts/ed_v%d_dec16"%v)
g=read(a(817)/"gold.json")
c=g['classes']
r=read(a(823)/"labels.json")
h=g['rows']
count=collections.defaultdict(collections.Counter)
for row in h[:2436]:
 for u,v,t,l,y in row['hits']:count[tuple(row['ids'][u:v+1])][c.index(y)]+=1
doc=[];idx=[];y=[];j=[];ts=[];raw=[]
off=0
for row in h[2436:2872]:
 for u,v,t,l,sense in row['hits']:
    j.append(off+v);doc.append(row['doc']);ts.append(tuple(row['ids'][u:v+1]));raw.append(t)
    y.append(c.index(sense))
 off+=len(row['ids'])
Y=np.array(y);order=[]
groups={}
for i in range(len(y)):
 groups.setdefault((ts[i],c[y[i]][0]),[]).append(i)
for k,gg in groups.items():
 for u,v in itertools.combinations(gg,2):
    if y[u]!=y[v] and doc[u]!=doc[v]:
        order.append([u,v]);break
ii=np.array(order)
prior=np.array([[count[ts[i]][y[i]] for i in pair] for pair in order])
t0=np.array(j)[ii]
t1=Y[ii]
loc=np.array([[6534+o+t for t in row[5]]for o,row in zip(np.load(a(858)/"paired.npz")["offsets"],r)])
tag=np.array([[c.index(y)for y in row[6]]for row in r])
out=np.load(a(861)/'logits.npz')
assert t0.shape==(47,2) and tag.shape==(128,2)
margins={}
for name in out.files:
    p=out[name][t0]
    delta=np.take_along_axis(p,t1[...,None],2).squeeze(-1)-np.take_along_axis(p,t1[:,::-1,None],2).squeeze(-1)
    shift=delta.mean(1)
    bias=abs(delta[:,0]-delta[:,1])/2
    both=(p.argmax(2)==t1).all(1)
    assert int(both.sum())==report['contrast']['conditions'][name]['pairs']
    margins[name]=dict(shift=float(np.median(shift)),bias=float(np.median(bias)),positive=int((shift>0).sum()),rival=int((shift>bias).sum()),both=int(both.sum()))
report['margins']=margins
u=np.load(a(862)/'sense.npz')
report['dual']={}
for mode in ['normal','kc','both','no_kc']:
    ix=loc-6534
    hits=(u[mode+'_score'][ix].argmax(2)==tag).all(1)
    d=hits.reshape(-1,2).all(1)
    ctx=u[mode+'_kc'][ix]
    report['dual'][mode]=dict(both=int(hits.sum()),orders=int(d.sum()),cosine=float(np.median((ctx[:,0]*ctx[:,1]).sum(1))) if mode!='no_kc' else None,
       words={r[i][1]:int(d[i//2:i//2+8].sum())for i in range(0,128,16)})
report['recon']={}
for name,source,key,rows in [('web',864,'web_',read(a(817)/'inputs.json')[2436:2872]),('dual',864,'dual_',read(a(823)/'inputs.json')),('D',863,'',read(a(850)/'inputs.json')[512:])]:
    z=np.load(a(source)/'pred.npz')
    ids=np.concatenate(rows);of=z[key+'offsets']
    assert np.array_equal(of,np.cumsum([0]+list(map(len,rows))))
    stat=dict(rows=len(rows),positions=len(ids),cut=sum(int(bool(set(row[:-1])&{13,30,0}))for row in rows))
    for k in ['full','split']:
        errors=z[key+k]!=ids
        stat[k]=dict(errors=int(errors.sum()),whole=int((np.add.reduceat(errors,of[:-1])==0).sum()))
    report['recon'][name]=stat
guard()
from data_ed_v779 import tokenizer
tok=tokenizer()
m=np.load(a(865)/'pred.npz')
f=np.load(a(863)/'pred.npz')
v=np.load(a(862)/'edits.npz')
t=np.load(a(866)/'pred.npz')
u=np.load(a(868)/'pred.npz')
z=np.load("runs/ed_v852_dec16/usage.npz")
assert np.array_equal(f['old'],f['full']) and np.array_equal(f['full_normal'],z['pred'][-8400:])
assert all(np.array_equal(m['offsets'],b['offsets'])for b in (t,u))
assert np.array_equal(m['offsets'][2658:]-73121,f['offsets'])
for k in ['full','split']:
    for level in ['normal','kc','both']:
        yes=(v[level+'_gate']>0)&(f['score_'+k]>.5)
        assert np.array_equal(np.where(yes,v[level+'_pred'],f[k]),f[k+'_'+level+'_gate'])
def panels():
 for j,start,skip in [(839,0,960),(842,1782,576)]:
    for i,t in enumerate(read(a(j)/"score.json")):
        n=start+skip+i
        yield n,'ABCP'[t[1]],t[0],t[2],t[3],[t[-1][1]]if t[-1][5] in (0,1)else [],[t[-1][0]] if t[-1][0]>=0 else [], [t[-1][5]]
 for i,(kind,txt,goal,ns,es,ys)in enumerate(read(a(850)/"score.json")):
    yield 2658+i,'D',kind,txt,goal,ns,es,ys
rows=list(panels())

assert len(rows)==1298
plan=read(a(866)/'proposal.json')
docs=read(plan['input'])+read(plan['new_input'])+read(plan['readings'])[512:]
inputs=np.concatenate(docs)
locs=read(plan['locs'])
seen={r0[j0[1]]for r0,j0 in zip(read(plan['readings'])[:512],locs)}
assert len(seen)==64
written=np.isin(inputs,list(seen))
assert np.array_equal(written,u['valid'])
report['support']=dict(types=len(set(inputs.tolist())),writers=len(seen),min_writer=float(t['support'][written].min()),max_outside=float(t['support'][~written].max()),aliases=len(set(inputs[(t['support']>.5)&~written].tolist())),alias_positions=int(((t['support']>.5)&~written).sum()))
fd=defaultdict(Counter)
records=[]
for i,group,kind,txt,goal,ns,es,ys in rows:
    l,r=m['offsets'][i:i+2]
    x=tok.encode_ordinary(txt); y=tok.encode_ordinary(goal)
    assert x==docs[i] and len(y)==len(x)==r-l
    assert [q for q in range(len(x))if x[q]!=y[q]]==([]if group=='P'else es)
    for q in es:fd[group].update(form=int(m['form'][l+q]>.5),n=1)
    records.append((i,group,kind,l,r,np.array(y),ns,es,ys))
report['form']=fd
report['prototypes']=[tok.decode([int(k)])for k in m['prototypes']]
assert report['prototypes']==[' host',' carry']
def evaluate(output,ref=0,links=None):
    stats=defaultdict(Counter)
    for i,group,kind,l,r,y,ns,es,ys in records:
        if l<ref:continue
        right=output[l-ref:r-ref]==y
        words=int(right[es].sum())
        cnt=Counter(rows=1,targets=len(es),correct=words,whole=int(right.all()),other_errors=int((~right).sum())-len(es)+words)
        if links is not None:
            for q,noun in zip(es,ns):
                ix=l+q
                ok=int(links[ix]==l+noun)
                j=np.searchsorted(t['bounds'],ix,side='right')
                n=int(written[t['bounds'][j-1]:t['bounds'][j]].sum())
                cnt.update(link=ok,joint=ok*int(right[q]),available=int(links[ix]>=0),two=int(n==2),right_two=int(n==2 and right[q]),link_two=int(n==2)*ok)
        stats[group].update(cnt)
        if ref or group in 'BDP':stats[group+'_'+kind].update(cnt)
    return stats
report['scope']={}
for k in f.files:
    if not k.startswith(('full_','split_')):continue
    report['scope'][k]=evaluate(f[k],73121)
report['panels']={'orig':evaluate(z['pred'])}
loc=np.repeat(m['offsets'][:-1],np.diff(m['offsets']))+m['link']
for name in ['usage_old','usage_all','usage_evidence','mixed_all','inverse_all']:
    report['panels'][name]=evaluate(m[name],links=loc)
for kind,source,modes in [('loose',t,['nearest','edge','backoff','shuffled']),('strict',u,['interaction','edge','no_kc','reverse','position','first','last'])]:
    for name in modes:
        where=source[name+'_pos']
        for variant in ['usage','mixed','inverse'] if name in ['nearest','interaction','position'] else ['usage']:
            z0=source[name+'_'+variant]
            expected=np.where(where>=0,m['prototypes'][(m[variant+'_margin'][np.maximum(where,0)]<0).astype(int)],m['base'])
            assert np.array_equal(expected,z0)
            report['panels'][kind+'_'+name+'_'+variant]=evaluate(z0,links=where)
        guard()
report['breakdown']={}
for k in ('A','B','C','D'):
    examples={}
    counts=Counter()
    for i,g,kind,l,r,y,ns,es,ys in records:
        if k!=g:continue
        for q,n0,t0 in zip(es,ns,ys):
            ix=docs[i][n0]
            value=m['usage_margin'][l+n0]
            z1=(int(value<0)==t0 and abs(value)>.5)
            if ix in examples:assert examples[ix]==z1
            examples[ix]=z1
            counts.update(n=1,on_true_object=int(z1),written=int(written[l+n0]))
    report['breakdown'][k]=dict(**counts,n_types=len(examples),type_right=sum(map(int,examples.values())))
assert report['panels']['strict_position_usage']['D']['correct']==192
assert report['panels']['strict_interaction_usage']['D']['right_two']==20
# A fixed readout on the same word cannot solve opposite labels for that word.
# Keep per-kind output for key comparisons only.
for name,parts in report['panels'].items():
    if name not in ['orig','usage_evidence','strict_edge_usage','strict_interaction_usage','strict_position_usage','loose_nearest_usage']:
        report['panels'][name]={k:v for k,v in parts.items()if len(k)==1}
guard()
payload=(json.dumps(report,sort_keys=True,indent=1,allow_nan=False)+'\n').encode()
assert b'Users' not in payload and b'.com' not in payload
output.mkdir(exist_ok=False)
with (output/'metrics.json').open('xb')as file:file.write(payload)
print('review PASS',sha(output/'metrics.json'),len(payload),time.monotonic()-clock)
print(report['breakdown'])
for key in ['strict_position_usage','strict_position_inverse','strict_position_mixed']:
 print(key,[report['panels'][key][g]['correct']for g in 'ABCPD'])
