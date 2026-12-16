"""Verify released aggregates only, from this directory. No training or inference."""
import json
from pathlib import Path
z=json.loads((Path(__file__).with_name('interval_summary.json')).read_bytes())
for v,u in z['stats'].items():
    g=u['long']
    assert g['n']==519 and g['las_n']==17284 and g['far_las_n']==2784
    assert g['far_las']==sum(g[k]for k in ('d_5_9','d_10_19','d_20_more'))
    assert g['las']==g['d_root']+g['far_las']+g['d_1']+g['d_2_4']
    assert g['joint']==0 and g['no_word']==404 and g['event_n']==1174
    assert g['las']+g['only_type']+g['wrong_head']==g['las_n']
    assert u['all']['las_n']==45293 and u['all']['n']==3329
    assert z['runs'][v]['updates']==392 and z['runs'][v]['exposure']==48608
    if v!='731':
        a=u['held']
        assert a['n']==72 and a['missing']==a['text']==0
        assert a['linked_date']<=a['full_roles']<=a['core']<=a['main']
    print(v,round(100*g['far_las']/g['far_las_n'],2),g['las'],g['joint'])
assert z['gpu']['updates']==0 and z['gpu']['peak_private']>z['gpu']['cap']
assert z['gpu']['cost']['weights']==426273984
print('Aggregate checks passed')
