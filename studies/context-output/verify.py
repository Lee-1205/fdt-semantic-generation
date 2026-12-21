"""Validate package contents and cross-check measurements without model data."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
assert __debug__
files=json.loads((p/'hashes.json').read_bytes())
for name,expected in files.items():
    assert Path(name).name==name and hashlib.sha256((p/name).read_bytes()).hexdigest()==expected
s=json.loads((p/'scores.json').read_bytes())['CONTEXT_OUTPUT']
c=s['cpu']
assert c['completed']==3 and c['all_gone'] and not c['neural_updates'] and not c['stops']
m=s['natural']
assert m['methods'][4]=='neighbor' and m['methods'][5]=='rotated'
for cond in ['full','alternative']:
    q=m[cond]['all']
    assert q['n']==12960 and max(q['hits'])<=q['ceiling']<=q['n']
    assert q['hits'][4]==q['hits'][0]+q['rescue']-q['damage']
    assert m[cond]['paired'][0]==0
assert m['full']['all']['hits']==[6868,6213,6472,6652,6524,6286,6631,5425]
a=s['authored']
assert a['rows']==a['correct_position']==a['stats']['original']['correct']==80
assert a['stats']['alternative_neighbor']['correct']==a['donor']['own']==46
assert a['donor']['after']==19 and a['stats']['alternative_neighbor']['both']==12
d=s['diagnosis']
assert d['inventory']['empty_alt']==1183 and d['inventory']['alt']==4700
assert sum(z['hits'] for z in d['by_support'].values())==46
assert sum(z['n'] for z in d['by_support'].values())==80
assert d['realizer']['consistent']==d['realizer']['emitted']
assert not d['interventions']['removed_object'] and not d['interventions']['removed_verb']
assert s['aligned']['aligned_prior']==40 and s['aligned']['neighbor_changes']==11 and s['aligned']['subject_drops']==40
f=s['factorial']
assert f['replay']==80 and f['label_changes']==[11,7,11,0] and sum(f['of_eleven'].values())==11
assert f['pos_hits']+f['neg_hits'][0]==a['stats']['alternative_neighbor']['correct']
assert f['joint_hits']==[19,21,19,24] and f['alignment_equal']==40
for i,h in enumerate(f['neg_hits']):
    assert h==f['pos_hits']-f['positive_to_negative_loss'][i]+f['positive_to_negative_gain'][i]
    assert h==f['joint_hits'][i]+f['positive_to_negative_gain'][i]
print('Verified',len(files),'files and aggregate comparisons')
