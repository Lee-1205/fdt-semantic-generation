from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores');r=read('repair');rank=read('rank')
for group in (s,r):
    for kind in ('top','pairs'):
        for row in group[kind].values():
            h=row['hits']
            assert all(0<=x<=row['n'] for x in h.values())
            for k,d in row['delta'].items():
                left,right=k.split('_',1)
                assert h[left]-h[right]==d['gain']-d['loss']
for k,v in rank.items():
    for m,x in v.items():
        p=s['pairs'][m]
        assert p['hits'][k]==x['both_top']['1'] and p['n']==x['n']
        a,b,c,d,e=[x['both_top'][str(t)]for t in (1,5,10,50,100)]
        assert 0<=a<=b<=c<=d<=e<=x['n']
        assert x['both_prefer']+x['equal_preference']+x['both_reversed']==x['n']
    for field in ('n','both_prefer','relative_direction','ties','equal_preference','both_reversed'):
        assert sum(v[m][field]for m in ['both_targets','excluded','other'])==v['all'][field]
assert s['top']['supported']['n']==17399 and s['top']['all']['n']==28375
assert s['top']['supported']['hits']['base']==4394 and s['top']['supported']['hits']['coverage']==5361
assert s['fit']['1254']['total']==1024*1023//2 and s['fit']['1254']['pairs']==193009
assert s['pairs']['excluded']['n']==865 and s['pairs']['excluded']['hits']['coverage']==1
assert r['lost']==r['restored']==2 and r['pairs']['excluded']['hits']['zero']==3
assert r['top']['withheld_supported']['hits']['coverage']-r['top']['withheld_supported']['hits']['zero']==24
m=r['decomposition']['mean_margins']
for i in (0,1):
    assert abs(m['combined'][i]-sum(m[k][i]for k in ('calibration','frequency','grammar','prior','context')))<1e-5
print('Verified',len(pins),'files and aggregate results')
