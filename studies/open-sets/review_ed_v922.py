"""Aggregate separate held-out scores after verified terminal status."""
import sys,hashlib,json,os,shutil
from pathlib import Path
sys.path.insert(0,'scripts')
def read(p):return json.loads(Path(p).read_bytes().decode('utf-8-sig'))
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
assert shutil.disk_usage('.').free>110*2**30
import numpy as np
A=Path('research/artifacts/ed_v909_dec17')
s=Path('research/artifacts/ed_v900_dec17/scoring.json')
assert hashlib.sha256(s.read_bytes()).hexdigest()=='9e9a3754e86756d3585446983f0a60358db9fa417ead363c87311c58f73b6361'
t=read(s)['test']; x,y,z=[np.load(A/(k+'.npz'))for k in ('single','joint','scoped')]
ids=x['rows'];p,q=x['prob'],y['prob'];assert np.array_equal(p,z['prob'])
a,b=p.argmax(-1),q.argmax(-1)
h=[];k=0
for i in ids:
    w,ls,doc,ii=t[i]
    for j,c in ls:h.append([k+j,c,min(j,len(w)-j-1),doc])
    k+=len(w)
assert k==len(p)
j,c,d,doc=np.array(h).T
def block(f):
    l=j[f];ok=a[l]==c[f];other=b[l]==c[f]
    return dict(n=len(l),isolated=int(ok.sum()),joined=int(other.sum()),changed=int((a[l]!=b[l]).sum()),lost=int((ok&~other).sum()),gained=int((other&~ok).sum()))
out=dict(n=len(p),docs=len(set(doc)),pairs_diff_doc=sum(int(t[u][2]!=t[v][2])for u,v in zip(ids[::2],ids[1::2])),all=block(d>=0),inner=block(d>=2),edge=block(d<2),labels_equal=bool(np.array_equal(p,z['prob'])),hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in A.glob('*.npz')})
boundary=out

E=Path('../outputs/FDT_OPEN_SETS_20261217_evidence')
E.mkdir()
def save(k,x):
    with (E/(k+'.json')).open('x')as f:json.dump(x,f,indent=1)
def asset(i):return Path('research/artifacts/ed_v'+str(i)+'_dec17')
plans={}
for i in [909,910,911,912,913,914,915,'915b',916,917,918,919,920,921]:
    watch.check()
    root=asset(i)
    check=read(root/'cpu_preflight_owned/final_status.json')
    assert check['exit']['all_owned_processes_gone'] and check['status']==('STOPPED'if i==915 else 'CPU_PREFLIGHT_PASS')
    plans[str(i)]=dict(status=check['status'],plan=hashlib.sha256((root/'proposal.json').read_bytes()).hexdigest(),files={k.name:hashlib.sha256(k.read_bytes()).hexdigest()for k in root.iterdir()if k.is_file()})
for k in ['metrics.json','examples.json','contrasts.npz']:assert plans['915']['files'][k]==plans['915b']['files'][k]
run=Path('runs/ed_v911_dec17')
p=read(run/'plan.json');ob=read(run/'root_terminal_native.json')
assert not ob['remaining'] and len(ob['seen'])==4 and ob['ownerExit']==0 and read(run/'final_status.json')['exit']['all_owned_processes_gone']
plans['gpu']=dict(plan=ob['sha'],calls=read(run/'result.json')['calls'],seconds=read(run/'result.json')['seconds'])
save('audit',plans)
save('boundary',boundary)
scope={}
for version in [910,912,920]:
    watch.check()
    import numpy as np
    from data_ed_v779 import tokenizer
    t=tokenizer()
    A=Path('research/artifacts/ed_v%d_dec17'%version+'')
    f=Path('research/artifacts/ed_v893_dec16/scoring.json')
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='6d42c9a621f4d7faa239d64ab2afc11d0fe3293f1ce2299a4f6e5782dcdcb8d7'
    r=read(f)[1536:]
    new=Path('research/artifacts/ed_v911_data_dec17/scoring.json')
    assert hashlib.sha256(new.read_bytes()).hexdigest()=='379d0c26d13a71ebe8de03fea806c44c58f71dfd9e8cbcaf5904455fbfa14f35'
    if version!=910:r+=read(new)
    u=dict(np.load(A/'output.npz'))
    old=np.load('runs/ed_v895_dec16/early_384.npz')
    assert np.array_equal(u['base'][:1024],old['normal'])
    arms=['base','role','graph','both','invert','reverse','negate']
    def truth(v,arm):
        w=v['target'].copy()
        if arm=='invert':w[-2]={34552:35612,35612:34552}[w[-2]]
        if arm=='reverse':w[3],w[5]=w[5],w[3]
        if arm=='negate':
            if len(w)==14:assert w.pop(11)==625
            else:w.insert(11,625)
        return w+[199998]*(15-len(w))
    def decode(row):return t.decode([int(i)for i in row[:row.tolist().index(199998) if 199998 in row else 15]])
    ok={k:(u[k]==np.array([truth(v,k)for v in r])).all(1)for k in arms}
    def report(ix):return {k:int(ok[k][ix].sum())for k in arms}
    
    
    scope[str(version)]={}
    for name,sel in [('old',slice(0,1024)),('new',slice(1024,None))]:
        if version==910 and name=='new':continue
        tags=np.array([v['panel']for v in r])[sel]
        scope[str(version)][name]=dict(n=len(tags),total=report(sel),panel={k:report(np.arange(len(r))[sel][tags==k])for k in sorted(set(tags))},lost=int((ok['base'][sel]&~ok['both'][sel]).sum()),fixed=int((~ok['base'][sel]&ok['both'][sel]).sum()))
    save('english_'+str(version),[dict(id=i,source=v['source'],answer=v['answer'],outputs={k:decode(u[k][i])for k in arms},correct={k:bool(ok[k][i])for k in arms})for i,v in enumerate(r)])
b=np.load(run/'features.npz')
assert np.array_equal(b['emitted'],np.concatenate([v['ids']for v in r[1024:]]))
save('events',scope)
save('summary',dict(boundary={k:v for k,v in boundary.items()if k!='hashes'},events=scope,tree=read(asset(914)/'stats.json'),detail=read(asset('915b')/'metrics.json'),topic=read(asset(917)/'metrics.json'),word=read(asset(918)/'stats.json'),word_test=read(asset(919)/'metrics.json')))
print(scope['920']['new']['total'],plans['gpu'],E)
