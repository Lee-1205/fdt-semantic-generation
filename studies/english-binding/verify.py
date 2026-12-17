from pathlib import Path
import hashlib,json
d=Path(__file__).resolve().parent
def read(n):return json.loads((d/(n+'.json')).read_bytes())
pins=read('hashes')
for name,digest in pins.items():
    assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest
r=read('results');p=r['panel'];c=read('clauses');g=read('factorization')
assert __debug__ and r['updates']==3864 and sum(r['calls'].values())==4320
for k,targets in [('previous',[1195,935,715,615]),('roles_normal',[1195,1041,878,744]),('tree_normal',[1195,1023,901,755]),('tree_noP',[1195,655,531,429]),('tree_noC',[1195,1026,879,742]),('tree_rotateC',[1195,1026,866,728])]:
    assert [a+b for a,b in zip(p['dev'][k]['all'],p['transfer'][k]['all'])]==targets
for k,v in c['all'].items():assert c['dev'].get(k,0)+c['transfer'].get(k,0)==v
a=c['all'];o=g['order']
assert a['new_structure']==a['roles']-a['missing']-a['surplus']+a['both']==o['count']==697
assert o['realized']==o['count']-a['order_bad']==578
assert o['count']-o['upper']==o['unavoidable']==93
assert a['new_core']==755 and a['new_strict']==418 and a['new_ordered']==438
print('Verified',len(pins),'files, 1195 events, 755 English triples, 438 scoped clauses')
