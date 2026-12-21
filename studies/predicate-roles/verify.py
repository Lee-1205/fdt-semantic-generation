"""Verify the public aggregate, file inventory, and consistency of evidence."""
import hashlib,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
assert __debug__
manifest=json.loads((here/'hashes.json').read_bytes())
assert set(manifest)=={f.name for f in here.iterdir() if f.is_file() and f.name!='hashes.json'}
for name,h in manifest.items():
    f=here/name
    assert f.resolve().parent==here and hashlib.sha256(f.read_bytes()).hexdigest()==h
    if name.endswith('.py'):compile(f.read_bytes(),name,'exec')
data=json.loads((here/'scores.json').read_bytes())
assert sum(c['completed'] for c in data['runs'])==35
assert all(c['all_gone'] and c['neural_updates']==0 for c in data['runs'])
assert [i for c in data['runs'] for i in c['stops']]==[1803,1819,1823]
for k,c in data['cross'].items():
    a,b,d,e=c['cross']
    assert a+b+d+e==192 and b+e==c['lex'] and d+e==c['sense']
    assert all(sum(t[i] for t in c['by'].values())==c['cross'][i] for i in range(4))
    assert c['sense']==data['summary']['controls']['sense'][k]['correct']
    assert c['lex']==data['summary']['controls']['english'][k]['new']['correct']
z=data['verification']
assert z['collision']['full_packet']==144
assert z['intervened']==252 and set(z['actor_intervention'].values())=={252}
assert z['lexical']['scores']['locked']['joint']==58 and z['lexical']['scores']['old']['joint']==56
for k,n in [('1811',120),('1816',204),('1818',264),('1826',288)]:
    t=z['tests'][k]
    r=t['report']['intact']
    assert r['hit']==n==r['known']['hit'] and r['other']['hit']==0
    assert r['n']==t['events']==r['known']['n']+r['other']['n']
    assert r['false_accept']==0 and r['hit']==sum(x['hit'] for x in r['by_root'].values())
    for field in [3,5,6]:assert t['report']['erase'+str(field)]==t['events']+t['other']
print('Verified',len(manifest),'files and public aggregate identities.')
