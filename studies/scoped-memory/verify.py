"""Verify source snapshots and the aggregate comparisons, offline."""
import hashlib,json
from pathlib import Path
assert __debug__
p=Path(__file__).resolve().parent
m=json.loads((p/'results.json').read_bytes())
for name,digest in m['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest,name
    compile(b,name,'exec')
assert sorted(int(k) for k,v in m['plans'].items() if v[0]=='STOPPED')==[859,867]
assert m['recheck']['rows']==13198 and max(m['recheck']['gaps'].values())<2e-7
assert m['mixing']['rank']==653 and m['mixing']['overwhelmed']==20
assert [m['nouns']['dev48']['correct'][k]for k in ['raw','legacy_write','usage_write','relation_write']]==[16,9,16,14]
assert [m['margins'][k]['both']for k in ['V821','context','lexical']]==[2,4,4]
assert [m['dual'][k]['orders']for k in ['normal','kc','both','no_kc']]==[14,16,17,12]
assert sum(x['full']['errors'] for x in m['recon'].values())==104
assert sum(x['split']['whole'] for x in m['recon'].values())==740
for x in m['recon'].values():assert x['split']['errors']==0
assert [m['scope'][k]['D']['whole']-m['scope'][k]['D_neutral']['whole'] for k in ['full_normal','split_both_gate']]==[107,120]
assert m['support']['writers']==64 and m['support']['aliases']==14
assert m['support']['min_writer']>=1-1e-6>m['support']['max_outside']
v=m['panels']
def total(name,col):return sum(v[name][k][col] for k in 'BD')
assert [total('strict_position_'+k,'correct')for k in ['usage','mixed','inverse']]==[576,280,0]
assert total('strict_position_usage','two')==240
assert [total('strict_'+k+'_usage','right_two')for k in ['position','edge','interaction','reverse','no_kc']]==[240,204,106,134,118]
assert v['strict_position_usage']['C']['available']==v['strict_position_usage']['C']['correct']==0
assert v['strict_position_usage']['P']['whole']==42
assert v['usage_evidence']['D']['joint']==158
assert v['loose_nearest_usage']['B']['link']==360
print('Verified',len(m['code']),'sources and aggregate results. No training or inference.')
