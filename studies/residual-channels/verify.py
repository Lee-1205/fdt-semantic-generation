from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
w=read('web')
for k in w['total']:
    for j,v in w['total'][k].items():assert v==w['dev'][k].get(j,0)+w['transfer'][k].get(j,0)
v=w['total']
assert [v[k]['correct']for k in ['plain_order_old','plain_legacy','plain_residual','split_residual','split_adjunct_residual']]==[438,526,562,580,580]
for k,entry in read('paired').items():
    a,b=k.split('--')
    assert v[a]['correct']-v[b]['correct']==entry['gain']-entry['loss']
for name,count,hits in [('controlled',1632,1171),('fresh',1134,509)]:
    case=read(name)
    for k,c in case.items():
        if k=='missing_collisions':continue
        scores=c['scores']
        t=scores['total']
        assert t['n']==count and t.get('correct',0)+sum(n for f,n in t.items()if f.startswith('failure_'))==count
        for prefix in ['group_','kind_','variant_']:
            for f in ['n','role','ordered','correct','rows','all_events']:
                assert sum(e.get(f,0)for g,e in scores.items()if g.startswith(prefix))==t.get(f,0)
    assert case['split_adjunct_residual']['scores']['total']['correct']==hits
assert read('fresh')['split_adjunct_residual']['scores']['kind_long']['all_events']==0
bound=read('controlled')['missing_collisions']['events']
assert bound['rows']-bound['ceiling']==74
x=read('usage')
assert all(x['collision_input'].values()) and sum(x['shared_count_hist'])==x['p']['active']
assert x['unique_nonempty_root_pairs']==24*14097
assert all(x[k]['used']==1024 and x[k]['slots']==24*x[k]['active'] for k in ['p','residual','c'])
assert read('lexical')['residual24']['one']==6564
print('Verified',len(pins),'files, 1195 web events, 1632 and 1134 controlled events')
