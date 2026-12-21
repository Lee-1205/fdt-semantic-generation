"""V1463. Score adjacent complement structures from predicted fuzzy dependency evidence.
No gold attributes, token IDs, sentence strings or previous route decisions in search.
"""
import numpy as np

def between(lo,hi):
    n=hi-lo
    assert n.min()>0
    i=np.repeat(np.arange(len(lo)),n)
    return i,lo[i]+np.arange(len(i))-(n.cumsum()-n)[i]

def top(i,x):
    mx=np.full(i[-1]+1,-np.inf)
    np.maximum.at(mx,i,x)
    win=np.flatnonzero(x==mx[i])
    sel=win[np.r_[True,np.diff(i[win])>0]]
    assert np.array_equal(i[sel],np.arange(len(mx)))
    return sel

class Evidence:
    def __init__(self,d,cls):
        self.o=d['o'];self.s=np.repeat(np.arange(len(self.o)-1),np.diff(self.o))
        self.lb=self.o[self.s];self.ub=self.o[self.s+1];self.len=self.ub-self.lb
        self.start=d['J'][self.s]+(np.arange(len(self.s))-self.lb)*self.len-self.lb
        self.A=d['A'];self.F=d['F'].astype('f')
        self.rel={r:self.F[:,j+2] for j,r in enumerate(cls['rel'])}
        self.pos={r:self.F[:,j+53] for j,r in enumerate(cls['pos'])}
        self.g=d['g']
    def arc(self,i,j,t=0):
        assert np.all(self.s[i]==self.s[j])
        return self.A[self.start[i]+j,t].astype('f')

def matrix(*cols):
    return np.column_stack([np.ones(len(cols[0]),'f'),*cols]).astype('f')

def log(x):return np.log(.005+x)
def lp(x):return -np.logaddexp(0,-x)

def design(a,P,M):
    pos,rel,arc=a.pos,a.rel,a.arc
    hit=P@M.T
    at=np.arange(len(P))
    k=np.flatnonzero((hit.max(1)>.999)&(at>=a.lb+2)&(at+3<a.ub))
    assert len(k)>0
    p=k-1
    u,s=between(np.maximum(a.lb[p],p-24),p)
    iv,v=between(k+2,np.minimum(k+25,a.ub[k]-1))
    il,l=between(k[iv]+1,v)
    ir,r=between(v+1,np.minimum(v+25,a.ub[v]))
    def argument(q,b,t):
        label='obj' if t else 'nsubj'
        nom=pos['NOUN'][b]+pos['PRON'][b]+pos['PROPN'][b]
        gap=abs(b-q)
        return matrix(arc(b,q),log(arc(b,q)),arc(q,b,t+1),log(arc(q,b,t+1)),
              rel[label][b],log(rel[label][b]),rel['expl'][b],rel['nsubj:pass'][b],
              nom,pos['PRON'][b],pos['VERB'][q],gap==1,np.log(gap),gap>7)
    m=k[iv];q=m-1
    pair=matrix(arc(m,v),log(arc(m,v)),arc(v,q),log(arc(v,q)),
        rel['ccomp'][v],log(rel['ccomp'][v]),rel['mark'][m],rel['advmod'][m],
        pos['SCONJ'][m],pos['VERB'][v],pos['VERB'][q],pos['ADJ'][q],np.log(v-m),hit[m])
    return dict(k=k,p=p,u=u,s=s,iv=iv,v=v,il=il,l=l,ir=ir,r=r,
        S=argument(p[u],s,0),L=argument(v[il],l,0),R=argument(v[ir],r,1),V=pair)

def route(a,b,fit):
    u,iv,il,ir=[b[i]for i in ('u','iv','il','ir')]
    x,y,z,t=(b[key]@fit[f] for key,f in [('S','subject'),('L','subject'),('R','object'),('V','edge')])
    si=top(u,x);li=top(il,y);ri=top(ir,z)
    # The event head's training weight on positives was six.
    event=a.F[b['v'],0]-np.log(6.)
    terms=np.column_stack([lp(x[si])[iv],lp(t),lp(y[li]),lp(z[ri]),lp(event)])
    weight=np.array([1.,1.,.7,.7,.65])
    score=terms@weight
    j=top(iv,score)
    rows=np.column_stack([b['s'][si],b['p'],b['k'],b['l'][li[j]],b['v'][j],b['r'][ri[j]]])
    assert np.all((np.diff(rows)>0)&(np.diff(a.s[rows])==0)) and np.isfinite(score).all()
    return dict(rows=rows,score=score[j],terms=terms[j],group=iv,candidate=b['v'],all_score=score,choice=j)
