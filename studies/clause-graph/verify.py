"""Offline integrity and aggregate checks. Does not rerun training or inference."""
from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(name):return json.loads((base/(name+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
assert s['fit']['train_sentences']==10281 and s['fit']['positive']==523
assert s['composition']['scores']=={'old_chains':323,'chains':643}
for name,initial,last,n in [('controls',1429,144,576),('first',1437,249,384),('second',1446,377,384)]:
    series=s['signed'][name]
    assert series[str(initial)]['checked']['exact']==last
    y=series['1450']['checked']
    assert y['rows']==y['exact']==y['both_governors']==y['affirm_child_exact']==y['affirm_matrix_exact']==n
assert s['signed']['second']['1450']['checked']['stable_repeat']==384
assert [s['nominal'][v]['scores']['all']['joint']for v in ('1454','1456')]==[191,256]
for version,tp in [('1448',2),('1450',6),('1456',6)]:
    panels=list(s['web'][version].values())
    assert sum(p['links_true']for p in panels)==tp and sum(p['links_gold']for p in panels)==27
    assert sum(p['single_output']['current']for p in panels)==32
assert sum(p['speaker_to_object_surface']for p in panels)==4
print('Verified',len(pins),'files and aggregate counts.')
