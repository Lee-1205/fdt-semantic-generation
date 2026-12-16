"""Controlled graph-only behavior and invariance checks. No corpus or weights."""
import torch
from scope_ed_v726 import Scope as Small
from scope_ed_v728 import Scope,apply
from copy import deepcopy
assert __debug__
def graph():
    return dict(ids=[1,2,3,4],heads=[2,3,4,0],types=[10,12,1,0],pos=[4,10,1,6])
u=graph();v=deepcopy(u);v['heads'][0]=4
assert apply(u,[(1,2,.40)],'both')==v
assert apply(v,[(1,2,.60)],'both')==u
assert apply(u,[(1,2,.40)],'learned')==u
for b in (u,v):
    assert apply(b,[(1,2,.50)],'both')==b
    assert apply(b,[(1,2,.03),(1,2,.99)],'both')==b
assert u==graph()
for field,index,value in [('types',2,3),('pos',3,1),('types',0,9),('pos',1,1)]:
    bad=graph();bad[field][index]=value
    assert apply(bad,[(1,2,.01)],'both')==bad
for net,n in ((Small(),1297),(Scope(),8426)):
    assert sum(t.numel()for t in net.parameters())==n
    assert net(torch.zeros(2,52)).shape==(2,)
print('PASS, scope topology and module contracts')
