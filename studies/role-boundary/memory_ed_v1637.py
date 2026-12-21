"""Adaptive Windows working budget for bounded, single CPU experiments.
All pressure signals and the legacy 6 GiB emergency ceiling stay active."""
from ed_memory_v576 import Watch as Base, MemoryStop, G, LIMITS, current

class Watch(Base):
    def ingest(self,r,t,initial=False):
        # Read Windows first. Keep commit, load, low-memory and rolling drop stops.
        sample=super().ingest(r,t,False)
        if initial or not hasattr(self,'ceiling'):
            if sample['ram']<10*G or sample['commit']<14*G:
                raise MemoryStop('startup headroom')
            # Reserve half the headroom for concurrent apps. Never increase an open budget.
            extra=min(sample['ram']-8*G,sample['commit']-10*G)//2
            bound=min(LIMITS['max_worker'],sample['private']+extra)
            self.ceiling=min(getattr(self,'ceiling',bound),bound)
            self.stats['adaptive_private_bytes']=self.ceiling
        if max(sample['private'],sample['peak_private'])>=self.ceiling:
            raise MemoryStop('adaptive worker headroom exhausted')
        return sample

if __name__=='__main__':
    row=dict(ram=14*G,total=32*G,commit=24*G,limit=52*G,load=57,low=False,private=0,peak_private=0,peak_ws=0)
    s=Watch();s.ingest(row,0,True);assert s.ceiling==3*G
    s.ingest(dict(row,ram=12*G,private=2*G,peak_private=2*G),1)
    s.ingest(dict(row,ram=18*G),2,True);assert s.ceiling==3*G
    for change in [dict(peak_private=3*G),dict(private=3*G),dict(low=True),dict(load=75),
                   dict(ram=8*G-1),dict(commit=10*G-1),dict(ram=10*G),dict(commit=20*G)]:
        z=Watch();z.ingest(row,0,True)
        try:z.ingest(dict(row,**change),3.8)
        except MemoryStop:pass
        else:raise AssertionError(change)
    for change in [dict(ram=10*G-1),dict(commit=14*G-1)]:
        try:Watch().ingest(dict(row,**change),0,True)
        except MemoryStop:pass
        else:raise AssertionError(change)
    a=Watch();q=a.check(True)
    print('10 stops and 2 GiB synthetic pass',q['ram']/G,a.ceiling/G)
