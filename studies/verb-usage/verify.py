from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
assert __debug__
def read(name):return json.loads((root/name).read_bytes())
for f,h in read('hashes.json').items():
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
s=read('scores.json')
assert s['cpu']['completed']==25 and s['cpu']['all_gone'] and not s['cpu']['stops']
assert s['cpu']['linear_solves']==153 and s['cpu']['neural_updates']==0
for k in ('initial','expanded','calibration','balanced','projection','full','identity'):
    obj=s[k].get('stats',s[k])
    assert obj['all']['size']==15415
    assert len(obj['matched']['both'])==len(obj['methods'])
    assert [a+b for a,b in zip(obj['rare']['hits'],obj['frequent']['hits'])]==obj['all']['hits']
    m=dict(zip(obj['methods'],obj['all']['hits']))
    assert m[obj['primary']]-m['common']==obj['gain']-obj['drop']
assert (m['common'],m['base_standard'],m['replace_standard'],m['add_standard'],m['null_replace_standard'])==(6275,7145,7339,7350,6984)
u=s['influence']['stats']
assert s['identity']['stats']['methods']==s['influence']['methods']
assert u['eligible']['hits']==s['identity']['stats']['all']['hits']
for key,src,n,hits in [('full_without_be','without_max',11396,143),('disjoint_without_be','novel_without_max',133,3)]:
    r=s['sensitivity'][key]
    assert r['total']==n==u[src]['n'] and r['net'][0]==hits
    assert u[src]['hits'][4]-u[src]['hits'][10]==hits
assert u['novel_multi']['n']==349 and u['novel_multi']['diff']==43
assert sum(b for a,b in s['sensitivity']['be_histogram'])==19
x=s['summary']
assert x['eligible']==192 and x['trained']==160
assert x['first']['zero']['silent']==320
for entry in [*x['first'].values(),*x['second'].values()]:
    assert entry['exact']==sum(entry['voices'])<=entry['selected']
    assert entry['both']*2<=entry['exact']<=320-entry['silent']
assert [x['second'][k]['exact']for k in ['prior','membership','alternate','light']]==[44,68,8,71]
print('File digests and aggregate controls verified')
