"""Check the released aggregates. No model or raw rows are bundled here."""
import json
from pathlib import Path
def load(name):
    return json.loads(Path(__file__).with_name(name+'.json').read_bytes())
def main():
    one,two,three=map(load,['subjects','lexical','rejection'])
    runs=one['runs'];stats=one['stats']
    assert runs['731']['order']==runs['732']['order']
    for tag in ['731','732']:
        u=runs[tag]
        assert u['updates']==392 and u['exposure']==392*124
        assert len(set(u['checkpoints']))==6 and u['end']==u['checkpoints'][-1]
        for row in u['history']:
            loss=row[3]+.50*row[4]+(.2 if tag=='732' else 0)*row[5]
            assert abs(row[0]-loss)<2e-6
    for tag in ['713','731','732']:
        u=stats[tag]
        for key,value in u['all'].items():
            assert value==sum(u[t].get(key,0)for t in ['web','gum'])
        assert u['all']['arcs']==45293 and u['all']['n']==3329
        assert u['long']['raw_joint']==0 and u['long']['n']==519
        for key,value in u['new'].items():
            assert value==sum(u[t][key]for t in ['none','outer','inner'])
            assert value==sum(u[t][key]for t in ['short_new','long_new'])
            assert u['pairs'][key]*2<=value
    for key,v in one['paired'].items():
        a,b=key.split('_')
        for metric,(inc,dec) in v['changes'].items():
            assert stats[b]['all'][metric]-stats[a]['all'][metric]==inc-dec
    for tag in ['short','embedded','long']:
        for v in two['full'].values():
            z=v[tag]
            assert z['joint']<=z['local_matrix']<=z['local']<=z['head']<=z['n']
    for tag in ['728','734']:
        u=two['full'][tag]['long']
        assert u['strict']<=u['through_time']<=u['plus_agent']<=u['local_matrix']
    stages=two['lex']|three['lex']
    for name,z in stages.items():
        for key,value in z['all'].items():
            assert value==sum(z[t].get(key,0)for t in ['web','gum'])
        assert z['all']['raw_all']==955 and z['all']['tokens']==46542
        assert z['long']['raw_joint']==0
    for key,delta in two['changes'].items():
        a,b=key.split('_')
        for k,(gain,lost)in delta.items():
            assert stages[b]['all'][k]-stages[a]['all'][k]==gain-lost
    a=stages['alphabet']['all'];b=stages['checked']['all']
    assert a['words']==b['words']==779 and a['raw_joint']==b['raw_joint']==454
    assert a['wrong']-b['wrong']==b['unresolved']-a['unresolved']==28
    assert sum(three['unrecovered'].values())==b['unresolved']
    assert three['mixture_equal'] and three['interventions_equal']
    assert two['controls']['linked']==68 and two['controls']['only']==70
    print('Aggregate checks passed. No model calls.')
if __name__=='__main__':main()
