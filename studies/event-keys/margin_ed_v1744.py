"""Conservative extra channel for unresolved lexical readings only."""
import numpy as np
from components_ed_v1096 import unit
from double_ed_v1728 import Output as Previous
class Output(Previous):
    def readout(self,packet,tick):
        t=super().readout(packet,tick)
        names=np.pad(packet['names'],((0,0),(0,4)))
        row,col=np.where((t==None)&~names)
        if not len(row):return t
        src=np.concatenate([packet['roles'],packet['detail']],1)[row,col]
        def first(x,W):
            tick();y=x@W.T
            i=y.argmax(1);u=np.arange(len(i));s=y[u,i];y[u,i]=-2
            return i,s,s-y.max(1)
        for k in range(0,len(src),128):
            z=src[k:k+128]
            i,u,b=first(unit(z@self.R),self.W)
            j,v,c=first(z,self.base)
            strong=(i==j)&(u>.85)&(v>.85)&(b>.005)&(c>.005)&(b+c>.02)
            for h in np.flatnonzero(strong):
                t[row[k+h],col[k+h]]=self.vocab[i[h]]
        return t
