import numpy as np
from components_ed_v1096 import unit
from lexeme_ed_v1224 import realize
def decode(z,y,t,load,read,tick):
    assert set(t)=={'link','actor','kind','suppress','deny','particle','post'}
    roots=read(1096,'roots');R=load(1222,'map')['R'];W=load(1096,'model')['lex']
    tag=t
    def order(y):
        qout=[]
        for i,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
            q=y['order'][i].copy()
            for k in np.flatnonzero(z['kind'][l:r]==20):
                if z['modes'][i,1] and not tag['post'][l+k]:continue
                q.remove(int(k))
                obj=[q.index(j)for j in q if j==2 or z['kind'][l+j]>=21]
                if tag['post'][l+k]:q.insert(max(obj)+1,int(k))
                elif q.index(1)<min(obj):q.insert(q.index(1)+1,int(k))
                else:q=y['order'][i].copy()
            qout.append(q)
        tick()
        return realize(z,dict(y,order=qout),[None]*len(y['values']))
    current=order(y)
    def spell(x):
        k=np.flatnonzero(x.any(1))
        r=[None]*len(x)
        if len(k):
            tick()
            sim=unit(x[k]@R)@W.T
            assert np.isfinite(sim).all()
            winner=sim.argmax(1);p=np.arange(len(k));mx=sim[p,winner]
            sim[p,winner]=-2
            for j,u in enumerate(k):
                if mx[j]>.70 and mx[j]-sim[j].max()>.02:r[u]=roots[winner[j]]
        return r

    actor=spell(t['actor']);particle=spell(t['particle']);words=spell(t['link'].reshape(-1,192))
    def render(deny,drop=False):
        polarity=spell(deny)
        result=[]
        for i,kind in enumerate(t['kind']):
            l=z['offset'][i]
            q=[k for k in current['order'][i] if not t['suppress'][l+k]]
            v=[current['values'][l+k] for k in q]
            if t['actor'][i].any():v[q.index(0)]=actor[i]
            if t['particle'][i].any() and not drop:v.insert(q.index(1)+1,particle[i])
            a,b,d,m,x=words[5*i:5*i+5]
            f=polarity[i]
            if kind==1:
                if f:v.insert(q.index(1)+1,f)
            elif kind==2:v=([f]if f else [])+[a]+v
            elif kind==3:v=[a]+([b,f]if f else [])+v
            elif kind==4:
                if f:v+= [',',f,d]+([m]if t['link'][i,3].any()else [])+[x]
            elif kind==5:v=[a]+v
            else:assert kind==0
            result.append(' '.join(v)if all(v)else None)
        return result
    return dict(base=y,layout=current,normal=render(t['deny']),zero=render(t['deny']*0),no_repair=render(t['deny'],True))
