"""Resource-relative CPU guard. No fixed per-process GiB cap or OS changes."""
from ed_memory_v512 import G, current, MemoryStop
import time

class Watch:
    def __init__(self):
        self.stats={'samples':0};self.failed=None;self.past=[];self.ceiling=None

    def check(self,initial=False):
        try:return self.ingest(current(),time.monotonic(),initial)
        except Exception as exc:
            self.failed=str(exc);self.stats['failure']=self.failed
            raise MemoryStop(self.failed) from exc

    def ingest(self,r,t,initial=False):
        if self.failed:raise MemoryStop(self.failed)
        if self.past and t<self.past[-1][0]:raise MemoryStop('clock anomaly')
        if not (0<r['ram']<=r['total'] and 0<r['commit']<=r['limit'] and 0<=r['load']<=100
                and min(r['private'],r['peak_private'],r['peak_ws'])>=0):raise MemoryStop('inconsistent measurement')
        d=self.stats;d['samples']+=1;d['latest']=r.copy()
        for n in ('private','load','peak_private','peak_ws'):d['max_'+n]=max(r[n],d.get('max_'+n,0))
        if r['low'] or r['load']>=75:raise MemoryStop('Windows RAM pressure')
        reserve=max(8*G,(r['total']+3)//4)
        initial=initial or self.ceiling is None
        if r['ram']<reserve+(2*G if initial else 0):raise MemoryStop('physical headroom')
        if r['commit']<(14 if initial else 10)*G:raise MemoryStop('commit headroom')
        if initial:
            usable=min(r['ram']-reserve,r['commit']-10*G)
            cap=r['private']+2*usable//3
            self.ceiling=cap if self.ceiling is None else min(cap,self.ceiling)
            d['adaptive_private_bytes']=self.ceiling
        if max(r['private'],r['peak_private'])>=self.ceiling:raise MemoryStop('adaptive budget exhausted')
        self.past=[s for s in self.past if t-s[0]<=4.]
        d['triggered_drop']=[]
        for i,n in enumerate(('ram','commit'),1):
            d['min_'+n]=min(r[n],d.get('min_'+n,r[n]))
            earlier=max(self.past+[(t,r['ram'],r['commit'])],key=lambda s:s[i])
            change=earlier[i]-r[n]
            d['drop_'+n]=change
            if change>d.get('peak_drop_'+n,-1):
                d['peak_drop_'+n]=change;d['peak_interval_'+n]=round(t-earlier[0],4)
            if change>=4*G:d['triggered_drop'].append(n)
        if d['triggered_drop']:raise MemoryStop('rapid memory depletion')
        if not self.past or t-self.past[-1][0]>=.125:self.past.append((t,r['ram'],r['commit']))
        else:
            a,b,c=self.past[-1];self.past[-1]=(a,max(b,r['ram']),max(c,r['commit']))
        return r

def checks():
    base=dict(total=32*G,ram=23*G,limit=64*G,commit=29*G,private=0,peak_private=0,peak_ws=0,load=29,low=False)
    z=Watch();z.ingest(base,0,True)
    assert z.ceiling==10*G
    for j in range(1,9):z.ingest(dict(base,private=j*G,ram=(23-j)*G,commit=(29-j)*G),j*2)
    z.ingest(dict(base,ram=25*G),20,True);assert z.ceiling==10*G
    n=0
    for initial,mods in [(False,[dict(private=10*G),dict(peak_private=10*G),dict(load=75),dict(low=True),
        dict(ram=7*G),dict(commit=9*G),dict(ram=19*G),dict(commit=25*G),dict(load=-1),dict(peak_ws=-1)]),
        (True,[dict(ram=9*G),dict(commit=13*G),dict(total=80*G,ram=21*G)])]:
        for q in mods:
            u=Watch()
            if not initial:u.ingest(base,0)
            try:u.ingest(dict(base,**q),3.9,initial)
            except MemoryStop:n+=1
            else:raise AssertionError(q)
    assert n==13
    return n
if __name__=='__main__':
    a=Watch()
    print('synthetic stops',checks(),'8GiB gradual pass, live available',a.check(True)['ram']/G,'relative cap',a.ceiling/G)
