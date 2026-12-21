"""Public aggregate and source integrity checks. No corpora or private checkpoints."""
import hashlib,json
from pathlib import Path
d=Path(__file__).resolve().parent
assert __debug__
def read(k):return json.loads((d/k).read_bytes())
h=read('hashes.json')
assert set(h)=={f.name for f in d.iterdir()if f.is_file()and f.name!='hashes.json'}
for f,b in h.items():
    z=(d/f).read_bytes()
    assert hashlib.sha256(z).hexdigest()==b
    if f.endswith('.py'):compile(z,f,'exec')
q=read('scores.json')
assert sum(s['completed'] for s in q['runs'])==43
assert sum(s['steps']for s in q['runs'])==5657
assert all(s['all_gone']and s['neural_updates']==0 for s in q['runs'])
a=q['verification']['panels']
assert sum(g['n_event']+g['n_relation']for g in a.values())==4192
assert sum(g['n_control'] for g in a.values())==1008
for k,g in a.items():
    n=g['n_event']+g['n_relation']
    v=g['final'];i=g['intervention']
    assert v['event']+v['relation']==n==i['voice']==i['toggle']==i['time']
    assert v['false_accept']==v['wrong']==sum(i['erasure_leaks'])==0
    assert i.get('reversed',0)==i.get('repeat',0)==g['n_relation']
    assert q['stability'][k]['availability'][0]==n
assert sum(q['stability'][k]['exchanged']for k in a)==3616
assert q['verification']['documents']['correct']==24
w=q['web'];assert sum(n for n,c in w['widths'])==w['panel']==771
assert sum(c for n,c in w['widths'])==w['after']['normalized']==12
b=q['binding']
for k,v in b['all'].items():assert v==b['short'][k]+b['long'][k]
assert b['all']['both']==177 and b['retained_without_sentence']==163
print('PASS. Aggregate arithmetic, inventory, source compilation and SHA256.')
