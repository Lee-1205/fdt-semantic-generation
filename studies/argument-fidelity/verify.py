from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
w=read('scores');c=read('cross');d=read('matched');q=read('correction')
def net(t,k):return t[k]['scores']['total']
for key,old,new in [('dev',329,331),('transfer',251,251),('controlled',1171,1216),('fresh',509,1057),('cross',811,1138)]:
    v=c if key=='cross' else w[key]
    a,b=net(v,'before'),net(v,'front')
    assert a['correct']==old and b['correct']==new and old+b['gain']-b['loss']==new
    assert b['strict']==net(v,'exchange')['swapped']
    assert b['total']==a['total'] and b['loss']==0
assert net(c,'front')['fixed_hidden']==186 and net(c,'front')['added_text']==141
assert net(c,'front')['total']==1176 and net(c,'front')['absent']==34
assert sum(g['inside']for g in d['matched']['front'].values())==728
assert all(g['inside']==g['standalone']==g['total']for g in d['matched']['front'].values())
assert d['boundary']==dict(n=14,identical=14)
assert c['front']['scores']['wh']['correct']==2
assert q['paired_swap']==1138 and q['n']==2 and all(y==2 for y in q['readouts'].values())
print('Verified',len(pins),'files and event totals, role swaps, matched lengths and spelling erratum')
