"""V1501. Train-only second-stage verifier. Never suggest an alternative answer."""
import numpy as np
from link_ed_v1463 import matrix
def risk(a,tr,P,M):
    s,p,k,l,v,r=tr['rows'].T
    # Predicted evidence that the chosen head conflicts with an intervening one.
    assert (np.diff(tr['rows'],axis=1)>0).all()
    far=tr['all_score'].copy()
    far[tr['choice']]=-1000
    second=np.full(len(k),-1000.)
    np.maximum.at(second,tr['group'],far)
    rel,pos,arc=a.rel,a.pos,a.arc
    def span(start,end,F):
        out=np.zeros((len(k),len(F)),'f')
        for j,(u,w) in enumerate(zip(start,end)):
            if u+1<w:out[j]=[arr[u+1:w].max()for arr in F]
        return out
    punct=pos['PUNCT']
    pre=span(s,p,[punct,rel['nsubj'],rel['aux:pass']])
    middle=span(k,l,[punct,rel['mark'],rel['nsubj'],pos['VERB'],pos['CCONJ']])
    internal=span(l,v,[punct,rel['nsubj'],pos['VERB']])
    post=span(v,r,[punct,rel['obj'],rel['nsubj'],pos['VERB'],pos['CCONJ']])
    margin=np.minimum(5.,tr['score']-second)
    return matrix(np.maximum(tr['terms'],-5),margin,pre,middle,internal,post,
        rel['expl'][s],rel['nsubj:pass'][s],rel['nsubj'][s],rel['nsubj'][l],rel['obj'][r],rel['iobj'][r],
        pos['VERB'][v],rel['advcl'][v],rel['ccomp'][v],rel['mark'][k],rel['obj'][k],
        arc(k,v),arc(v,p),arc(s,p),arc(l,v),arc(r,v),arc(v,l,1),arc(v,r,2),
        P[k]@M.T,np.log(p-s),np.log(l-k),np.log(v-l),np.log(r-v))
