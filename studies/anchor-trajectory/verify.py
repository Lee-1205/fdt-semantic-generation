"""Public integrity and consistency checks. No model or private corpus needed."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_bytes())
assert __debug__
for f,h in read('hashes.json').items():
    assert Path(f).name==f and hashlib.sha256((root/f).read_bytes()).hexdigest()==h
scores=read('scores.json')
q=scores['ANCHOR_TRAJECTORY']
p=q['trajectory']['points']
assert len(p)==9 and all(i['step']==j for j,i in enumerate(p))
assert all(a>b for a,b in zip(q['objective'],q['objective'][1:]))
assert abs((p[-1]['all']['hit']-p[0]['all']['hit'])*100-5)<.005
assert q['geometry']['top24'][0]==p[-1]['held_top10']['observed']
assert sum(q['query_moves']['0'])==q['held']==328
s=q['events']
assert s['counts']['after_sentence']+s['counts']['no_output']==s['total']==192
assert s['views']['H_verb']['converse']['correct']==8
assert s['views']['explicit_path_with_verb']['converse']['correct']==64
d=scores['DIRECTION_PROBE']
assert d['initial']['trained']==162 and d['corrected']['trained']==157
for k in ('prior','residual','lexical'):
    assert d['added'][k]['centered']['correct']<=d['added'][k]['raw']['correct']
assert all(x['cpu']['all_gone']and not x['cpu']['neural_updates']for x in scores.values())
print('Verified integrity and aggregate checks')
