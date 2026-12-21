"""Standard-library consistency checks on the public aggregate release."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
assert __debug__
files=json.loads((p/'hashes.json').read_bytes())
for name,expected in files.items():
    assert Path(name).name==name and hashlib.sha256((p/name).read_bytes()).hexdigest()==expected
s=json.loads((p/'scores.json').read_bytes())['FOUR_DOCUMENTS']
c=s['cpu']
assert c['completed']==5 and c['all_gone'] and c['unlaunched']==[1589,1590,1591]
assert not c['neural_updates'] and c['solves']==8 and not c['stops']
m=s['metrics'];a=m['allrows'];h=a['measures']
assert [a[k] for k in ['n','pairs','spellings','roots']]==[4909,433,207,141]
assert a['n']==m['noun']['n']+m['verb']['n']
assert s['train']['rows']==68391 and s['storage_only']['rows']==153559
assert abs(h['kp'][0]-1/3)<1.e-10 and round(h['stage8'][0]*100,2)==40.84
for k,v in a['paired'].items():
    l,r=k.split('-')
    assert abs(h[l][0]-h[r][0]-v[0])<1.e-7
assert a['paired']['sides-wrong'][0]<0
q=s['randomization']
assert q['stats']['permutations']==199
for key,v in q['masks'].items():
    for k in ['standard','stripped']:
        b=v[k]
        assert abs(b['actual']-b['null']-b['difference'])<1.e-7
    if key in m:assert abs(v['standard']['actual']-m[key]['measures']['neighbor'][0])<.001
assert q['masks']['noun']['stripped']['bootstrap'][0]<0
assert q['masks']['verb']['stripped']['bootstrap'][0]>0
print('Verified',len(files),'files and aggregate comparisons')
