"""Offline check of aggregate evidence. Standard library only."""
import json
from pathlib import Path

def main():
    r=json.loads(Path(__file__).with_name('width.json').read_text(encoding='utf8'))
    assert r['750']['order']==r['752']['order']
    assert r['memory']['16']['result']==r['memory']['1024']['result']
    for v in ['750','752']:
        trial=r[v]
        assert trial['exposures']==trial['step']*124==48608
        assert trial['lexical_positions']==[430940,430940]
        assert trial['private_peak_B']<6*2**30
        assert len(trial['moves'])==15 and min(trial['moves'])>0
        assert len(trial['shards'])==16
        long=trial['long']
        assert long['n']==519 and long['filled']==115 and long['no_word']==404
        print(v,trial['params'],trial['seconds'],long['las'],long['far_las'])
        out=trial['outputs']
        for mode,a in out.items():
            total,words,joint=a['all']
            assert total==3329 and 0<=joint<=words<=total
            assert all(a['web'][i]+a['gum'][i]==a['all'][i] for i in range(3))
            assert all(a['len_40'][i]+a['len_999'][i]==a['long'][i] for i in range(3))
            if mode!='old_E':
                win,loss=a['gains_losses']
                assert words==out['old_E']['all'][1]+win-loss
            assert a['roles']['full_roles']==59
            print(mode,a['all'],a['long'],a['roles']['linked_date'])
    for key in ['las','far_las','event_plus']:
        a,b=[r[v]['long'][key] for v in ('750','752')]
        n,lo,hi=r['intervals']['752_750'][key]
        diff=100*(a[0]/a[1]-b[0]/b[1])
        assert n==121 and lo<=diff<=hi
        print(key,round(diff,3),'pp',round(lo,3),round(hi,3))

if __name__=='__main__':main()
