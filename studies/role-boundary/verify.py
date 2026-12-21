"""Validate package contents and cross-check measurements without model data."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
assert __debug__
files=json.loads((p/'hashes.json').read_bytes())
for name,expected in files.items():
    assert Path(name).name==name and hashlib.sha256((p/name).read_bytes()).hexdigest()==expected
s=json.loads((p/'scores.json').read_bytes())
c=s['cpu'];last=s['prospective'];lc=last['cpu']
assert c['completed']+lc['completed']==37 and c['stops']==[1601,1603,1628] and not lc['stops']
assert c['all_gone'] and lc['all_gone'] and c['neural_updates']==lc['neural_updates']==0
assert s['classes']['hits']==[4467,2302,2246,2242] and sum(s['classes']['class_counts'])==5590
x=s['trace'];assert x['candidates']==93308 and x['words']==253 and x['parents']==23
for left,rhs in [('final_initial',1),('final_second',3),('final_source',0)]:
    assert abs(x[left]['mean']-x['mean'][9]+x['mean'][rhs])<1e-8
q=s['lexical']['natural']['full']['all']
assert q['hits']==[6868,6134,5837,5755,5954,5670,5648,5929]
assert q['hits'][4]==q['hits'][0]+q['rescue']-q['damage']
p=s['panels']
assert [p[str(i)]['original']['hit']for i in (1604,1610,1614,1618,1621,1625,1627,1633,1635)]==[369,570,576,492,512,502,512,112,128]
assert [p['1614']['terms'][k]['hit'] for k in ('frequency','local','aligned','core')]==[168,252,220,240]
for r in [*p.values(),last['results']]:
    assert r['any_control']==r['control_emissions']==r['passive_no_marker']==0
    assert r['emitted']==r['original']['hit']<=r['valid']==r['words_checked']<=r['total']
a=last['results']
assert a['total']==512 and a['controls']==64 and a['masked']==[478,478,496,496,496,496,496,512]
assert sum(last['prior_changes'].values())==16
for mode,n in zip(('original','negated','voice','swap','time_intervene','number_intervene'),(512,512,512,128,512,256)):
    assert a[mode]==dict(n=n,hit=n,wrong=0)
print('Checked',len(files),'files, anchor, transfer and intervention totals')
