"""Small CPU runs only. Preserve the earlier guards in all historical workers."""
from ed_memory_v576 import Watch as Original, MemoryStop, G, LIMITS, current

class Watch(Original):
    def ingest(self, r, t, initial=False):
        # Preserve the original pressure, rolling drop and runtime reserve checks.
        sample=super().ingest(r,t,False)
        if initial and (sample['ram']<10*G or sample['commit']<14*G):
            raise MemoryStop('insufficient startup headroom')
        if max(sample['peak_private'],sample['private'])>=1500*2**20:
            raise MemoryStop('small CPU worker memory ceiling')
        return sample

if __name__=='__main__':
    assert LIMITS['start_ram']==12*G and LIMITS['min_ram']==8*G and LIMITS['max_load']==75
    ok=dict(ram=10*G,total=32*G,load=68,commit=14*G,limit=48*G,low=False,private=1234,peak_private=5678,peak_ws=5678)
    z=Watch();z.ingest(ok,0,True);z.ingest(dict(ok,ram=9*G),1)
    for k,b,initial in [('ram',10*G-1,True),('commit',14*G-1,True),('low',True,False),
                          ('load',75,False),('ram',8*G-1,False),('commit',10*G-1,False),
                          ('private',1500*2**20,False),('peak_private',1500*2**20,False)]:
        try:Watch().ingest(dict(ok,**{k:b}),0,initial)
        except MemoryStop:pass
        else:raise AssertionError(k)
    for k in ('ram','commit'):
        s=Watch();s.ingest(dict(ok,**{k:ok[k]+4*G}),0,True)
        try:s.ingest(ok,3.9)
        except MemoryStop:pass
        else:raise AssertionError(k)
    print('10 synthetic stops passed',Watch().check(True))
