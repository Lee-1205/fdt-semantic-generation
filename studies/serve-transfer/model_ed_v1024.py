"""Contextual encoder and learned independent English decoder. No raw text or source indices in decode()."""
import torch,math
from torch import nn
from torch.nn import functional as F
def unit(x):return F.normalize(x,dim=-1)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,384))
        self.out=nn.Linear(128,128)
        self.ff=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
    def forward(self,x,pad):
        b,n=x.shape[:2]
        q,k,v=self.qkv(x).view(b,n,3,4,32).permute(2,0,3,1,4).unbind(0)
        att=((q@k.transpose(-1,-2))/math.sqrt(32)).masked_fill(pad[:,None,None,:],-1.e4).softmax(-1)
        x=x+self.out((att@v).transpose(1,2).reshape(b,n,128))
        return x+self.ff(x)
class Report(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.emb=nn.Sequential(nn.Linear(388,128),nn.LayerNorm(128))
        self.local=nn.Sequential(nn.Linear(128*3,128),nn.GELU(),nn.Linear(128,128))
        self.pos=nn.Parameter(.2*torch.randn(1,22,128))
        self.blocks=nn.ModuleList([Block(),Block()])
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,9))
        self.sense=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,4))
        self.pol=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,2))
        self.dynamic=nn.Parameter(torch.zeros(2,20,6))
        self.words=nn.Parameter(.08*torch.randn(2,4,20,98))
    def encode(self,x):
        pad=(x[:,:,:96].abs().sum(2)==0)
        u=self.emb(x)*~pad[:,:,None]
        both=F.pad(u,(0,0,1,1))
        v=u+self.local(torch.cat([both[:,:-2],u,both[:,2:]],-1))+self.pos
        for block in self.blocks:v=block(v,pad)
        logits=self.head(v).transpose(1,2).masked_fill(pad[:,None,:],-1.e4)
        att=logits.softmax(2)
        # Five distributed lexical constituents, two independent probabilistic choices.
        roles=unit(att[:,:5]@F.pad(x[:,:,:96],(0,2)))
        pool=att[:,5:]@v
        meaning=self.sense((pool[:,0]+pool[:,1])*.5)
        pol=self.pol((pool[:,2]+pool[:,3])*.5)
        return (roles,meaning.softmax(1),pol.softmax(1)),(logits[:,:5],meaning,pol)
    def decode(self,packet):
        roles,topic,pol=packet
        # Neural production, no reference, span, source length, lexical ids, word-order rules or EOS rule.
        expert=(pol[:,:,None]*topic[:,None,:]).flatten(1)
        stable=unit((expert@self.words.reshape(8,-1)).view(-1,20,98))
        att=(pol@self.dynamic.view(2,-1)).view(-1,20,6).mul(9).softmax(-1)
        return unit(att[:,:,:5]@roles+att[:,:,5:]*stable)
    def forward(self,x):
        z,h=self.encode(x)
        return self.decode(z),h,z
def objective(outs,role,aux,y,table):
    pred,(loc,topic,pol),z=outs
    locloss=F.cross_entropy(loc.reshape(-1,22),role.flatten())
    tag=F.cross_entropy(topic,aux[:,0])+F.cross_entropy(pol,aux[:,1])
    # Equal weight for each valid target position, including a learned EOS.
    dots=(pred*table[y.clamp_min(0)]).sum(-1)
    loss=((1-dots)*(y>=0)).sum()/(y>=0).sum()
    return locloss+tag+3.*loss,torch.stack([locloss,tag,loss])
