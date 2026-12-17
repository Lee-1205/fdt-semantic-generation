"""V1229. Reconstruct three anchor address selections and replay two specific authored examples through stored event rows. No fitting or inference."""
from pathlib import Path
import hashlib,json,shutil,sys
import numpy as np
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
assert __debug__ and shutil.disk_usage('.').free>110*2**30
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
out=Path('../outputs/FDT_OPERATOR_SCOPE_20261217_evidence')
assert H(out/'verified.json')=='eefe9ac3b54824c8deab87ca4ee25d5f642f42091452f1614ecc0f37c4b8ee04'
a=read(out/'verified.json')
for k,h in a['pins'].items():assert H(out/k)==h
for k,h in a['sources'].items():assert H(Path('scripts')/k)==h
def art(i):return Path('research/artifacts/ed_v%d_dec17'%i)
def ar(i,k):return dict(np.load(art(i)/(k+'.npz'),allow_pickle=False))
def ob(i,k):return read(art(i)/(k+'.json'))
with np.load(art(1096)/'model.npz')as h:
    D=h['D'];lex=h['lex'];counts=h['counts'];soft=h['soft']
idx=ob(1096,'roots');x=ob(1216,'source');raw=ar(1165,'codes')
z=ar(1219,'scope_trusted_packet');audit=ar(1219,'scope_trusted_audit')
def unit(t):return t/np.maximum(1.e-7,np.linalg.norm(t,axis=-1,keepdims=True))
def pick(a):return [(int(i),round(float(a[i]),4)) for i in np.argsort(-a)[:5]]
def trace(s):
    w=x[s];i=w.index('check');r=idx.index('check');l=z['offset'][s];assert audit['site'][l+1]==i+audit['o'][s]
    pw=soft[r]
    src=raw['address'][r];alpha=raw['mass'][r].astype('f')
    b=unit((alpha[:,None]*D[src]).sum(0))
    assert np.allclose(b,z['P'][l+1,:192],atol=2e-6)
    c=np.zeros(96,'f')
    for d in (-1,1,-2,2,-3,3,-4,4,-5,5):
        if not 0<=i+d<len(w) or w[i+d].lower()not in idx:continue
        j=idx.index(w[i+d].lower())
        if j!=r:c+=lex[j]*np.clip(np.log(counts.sum()/max(counts[j],1))-4,0,6)/abs(d)**.45
    cw=unit(np.maximum(unit(unit(c).astype('d'))@unit(D[:,96:].astype('d')).T-.12,0))
    choices=[set(np.argsort(-a)[:24][a[np.argsort(-a)[:24]]>0])for a in (pw,cw)]+[set(src[alpha>0])]
    j=ob(1224,'scope_family')
    v0=int(l);v1=int(z['offset'][s+1])
    values=j['values'][v0:v1];scope=z['scope'][v0:v1].tolist()
    assert values[1]=='check' and values[scope.index(2+s)]=='always'
    return dict(source=w,role=pick(pw),context=pick(cw),lexical=src[:5].astype(int).tolist(),
                union=len(set.union(*choices)),sizes=[len(t)for t in choices],
                values=values,scope=scope,kind=z['kind'][v0:v1].tolist(),order=j['order'][s],
                output=j['out'][s],inverted=ob(1220,'scope_invert')['out'][s],previous=ob(1218,'canonical')['out'][s])
q=[trace(0),trace(1)]
assert q[0]['inverted']==q[1]['output']and q[1]['inverted']==q[0]['output']and q[0]['previous']==q[1]['previous']
assert q[0]['role']==q[1]['role'] and q[0]['lexical']==q[1]['lexical']
assert D.shape==(1024,192) and raw['mass'].shape==(14097,24) and (raw['mass']>0).all()
assert all(len(set(x))==24 for x in raw['address'])
pins={str(i)+'/'+k:H(art(i)/k)for i,k in [(1096,'model.npz'),(1096,'roots.json'),(1165,'codes.npz'),(1216,'source.json'),(1219,'scope_trusted_packet.npz'),(1219,'scope_trusted_audit.npz'),(1218,'canonical.json'),(1220,'scope_invert.json'),(1224,'scope_family.json')]}
b=dict(pin_previous=H(out/'verified.json'),code=H(Path(__file__)),pins=pins,shape=list(D.shape),links=int(raw['address'].size),trace=q)
watch.check()
with (out/'trace.json').open('x')as f:json.dump(b,f,indent=1)
print(H(out/'trace.json'),q[0])
