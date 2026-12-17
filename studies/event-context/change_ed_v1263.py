"""A contextual residual trained only on within-prior variation. No other inputs at test time."""
import numpy as np
from contrast_ed_v1245 import row_features
from product_ed_v1232 import features,weights
class Change:
    def __init__(self,load):
        self.Q=dict(load(1231,'basis'));self.R=dict(load(1242,'read'))
        m=load(1232,'matrix')
        self.W=m['true'];self.b=m['true_b']
        self.K=dict(load(1248,'model'));self.U=dict(load(1262,'change'))
        self.w=weights()
    def scores(self,X,missing,guard):
        guard()
        assert X.shape[1]==594 and missing.shape==(len(X),)
        Z=features(X,self.Q,'true',self.w)
        S=Z@self.W+self.b
        w=np.where((missing!=0)[:,None],self.K['novel'],self.K['document'])
        full=np.zeros_like(S);common=full.copy()
        for j,t in enumerate(row_features(X,self.R['D'],self.R['G'],self.R['fr'],S)):
            guard()
            v=w[:,j,None]*t
            full+=v
            if j not in (0,1,6,7,8):common+=v
        # q = expectation of C given P,G. No other sentence or runtime estimate.
        U=self.U
        context=Z[:,201:]-Z[:,:201]@U['center']
        r=16*(context@U['contrast']);neg=16*(context@U['control'])
        unseen=(missing>0)[:,None]
        return dict(coverage=full,primary=full+r,control=full+neg,
                    weaker=full+.25*r,shift=full+unseen*(r-.75*common),raw=S,
                    delta=r,random=neg)
    def packet(self,X):
        Z=features(X,self.Q,'true',self.w)
        return Z[:,:201],Z[:,201:]-Z[:,:201]@self.U['center']
