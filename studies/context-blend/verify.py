"""Check public digests and cross-table counts using standard Python."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
assert __debug__
files=json.loads((p/'hashes.json').read_bytes())
for name,expected in files.items():
    assert Path(name).name==name and hashlib.sha256((p/name).read_bytes()).hexdigest()==expected
s=json.loads((p/'scores.json').read_bytes())['CONTEXT_BLEND']
a=s['intrinsic']
assert a['triples']==6502 and a['spellings']==499 and a['docs']==66
assert all(not r['changes'] for r in a['comparison'])
assert s['cpu']['stops']==[1581] and s['cpu']['completed']==12 and s['cpu']['all_gone']
assert s['cpu']['solves']==47 and s['cpu']['neural_updates']==0
for key,col in [('natural',3),('weighted',4)]:
    r=s[key]['full']['all']
    assert r['hits'][col]==r['hits'][0]+r['rescue']-r['damage']
    assert r['n']==12960 and max(r['hits'])<=r['ceiling']<=r['n']
assert s['weighted']['full']['all']['hits'][4]==7019
assert s['grammar']['changes']==0 and s['source']['exact_train']==0
for key,method,num in [('fixed','alternative_gate',54),('fixed_second','alternative_calibrated',38)]:
    m=s[key]
    assert m['correct_position']==m['rows']==m['stats']['original']['correct']==80
    assert m['stats'][method]['correct']==m['donor']['own']==num
    assert m['stats'][method]['original_repeated']==0
print('Verified',len(files),'files and the aggregate comparisons')
