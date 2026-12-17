from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores'); rank=read('rank')
assert s['fit']['main']['rows']==48797 and s['fit']['train']['real']['triples']==143800
assert s['fit']['control']['swapped']==71761
assert s['sense']['pos']['n']==6568 and s['sense']['pos']['words']==504
assert round(s['sense']['pos']['values']['true']['avg']*100,2)==57.05
for name in ['top','pairs']:
    for row in s[name].values():
        h=row['hits']
        for a,b in [('true','signed'),('true','switch'),('true','control'),('paired','true'),('paired','paired_control'),('paired','balanced')]:
            d=row['delta'][a+'_'+b]
            assert 0<=h[a]==h[b]+d['gain']-d['loss']<=row['n']
assert s['top']['supported']['n']==17399 and s['top']['all']['n']==28375
assert s['top']['supported']['hits']['true']==4394 and s['top']['supported']['hits']['paired']==4242
p=s['pairs']
for k,h in p['all']['hits'].items():
    for subsets in [('both_targets','one_target','neither_target'),('seen','excluded')]:
        assert sum(p[m]['hits'][k] for m in subsets)==h and sum(p[m]['n'] for m in subsets)==2800
for k,v in rank.items():
    for m,x in v.items():
        if m in p:
            assert p[m]['hits'][k]==x['both_top']['1'] and p[m]['n']==x['n']
        a,b,c,d,e=[x['both_top'][str(t)]for t in (1,5,10,50,100)]
        assert 0<=a<=b<=c<=d<=e<=x['n']
        assert x['both_prefer']+x['equal_preference']+x['both_reversed']==x['n']
        assert a<=x['both_prefer']-x['correct_direction_outside_top10']<=c
    for field in ('n','both_prefer','relative_direction','ties','equal_preference','both_reversed'):
        assert sum(v[m][field]for m in ['both_targets','excluded','other'])==v['all'][field]
assert p['all']['hits']['paired']==87 and p['excluded']['hits']['paired']==2
assert rank['paired']['both_targets']['median_true_rank']==4 and rank['paired']['excluded']['median_true_rank']==105
print('Verified',len(pins),'files, sense, top-1, paired and rank diagnostics')
