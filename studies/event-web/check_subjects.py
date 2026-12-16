"""Synthetic tests for candidate agreement, gradients and graph-only intervention."""
from subjects_ed_v731 import compete,exchange
from gate_ed_v737 import score
import torch
def test():
    torch.set_num_threads(1)
    weights=torch.eye(64)[:3].clone()
    weights[:,32:35]=torch.eye(3)
    x=weights[0].clone();x[1]=.10
    def key(a):return a.numpy().tobytes()
    k=key(weights[0]);j=key(x);null=key(torch.zeros(64))
    r=score(weights,{k,j,null},lambda op: None)
    assert r[k][0:2]==(0,0) and r[j][0:2]==(0,None) and r[null][0:2]==(None,None)
    a=(1,1,k,());b=(1,1,j,())
    graph=(False,(0,6,k,(a,(29,6,j,(b,)))))
    m=exchange(graph)
    assert m!=graph and exchange(m)==graph and m[1][3][0][2]==j
    ar=torch.zeros(1,4,5,requires_grad=True);rel=torch.zeros(1,4,45,requires_grad=True)
    mask=torch.tensor([[True,True,True,False]])
    y=torch.tensor([[[2,1,1],[0,0,6],[2,3,1],[-1,-1,-1]]])
    loss=compete(ar,rel,mask,y)
    loss.backward()
    assert ar.grad[0,0,2]<0 and ar.grad[0,2,2]>0 and rel.grad[0,0,1]<0
    assert ar.grad[0,3].count_nonzero()==rel.grad[0,3].count_nonzero()==0
    y[0,2,1]=1
    assert compete(ar,rel,mask,y).item()==0
    print('Subject and lexical control tests passed.')
if __name__=='__main__':test()
