"""V1204. Model-side event evidence. No target inputs.
Use both directions of predicted arcs. No word identity or supervision at inference."""
import numpy as np
from grammar_ed_v1187 import forward, encode
from event_ed_v1115 import states,language
from constrain_ed_v1192 import constrained
from order_ed_v1155 import polarity
from morph_ed_v1094 import Analyzer

def revised(lines,g,pred,guard):
    base=pred['base'];fuzzy=pred['fuzzy']
    t,stats=constrained(lines,g,base,fuzzy,guard)
    result=t.copy();offset=0;tags=g['tags']
    for i,s in enumerate(lines):
        if not i%128:guard()
        a=offset;offset+=len(s)
        if len(s)<5:continue
        h=int(tags[t[a]]=='WRB')
        if tags[t[a+h]]!='MD'and g['forms'].get(s[h].lower()+'|'+tags[t[a+h]])!='do':continue
        j=h+1
        if s[j].lower()in ("n't","n\u2019t"):j+=1
        if not s[j].istitle()or s[j].lower()in g['seen']:continue
        k=j+1
        while k<len(s) and k-j<=2 and tags[t[a+k]]=='RB':k+=1
        if k+1>=len(s)or not s[k].islower()or 'v'not in g['known'].get(s[k],[]):continue
        if g['forms'].get(s[k]+'|'+tags[t[a+k]],s[k])!=s[k]:continue
        result[a+j]=tags.index('NNP')
        result[a+k]=tags.index('VB')
        if s[k+1].istitle() and s[k+1].lower()not in g['seen']and tags[fuzzy[a+k+1]]=='NNP':
            result[a+k+1]=tags.index('NNP')
    return t,result

def numeric(lines,g,bank,index,t,guard):
    table=encode(lines,g,bank,index,guard,t)
    return language(states(table,bank['D'],guard)),table['o']

def evidence(b,cut,o,tags,X,g,classes,learn):
    n=len(tags);at=np.arange(n);span=np.diff(cut)
    ids=np.repeat(np.arange(len(span)),span)
    base=np.repeat(o[:-1],np.diff(o))
    edge=b['parent'];root=(edge<0)
    gov=np.where(root,at,base+edge)
    sub,obj=(b['indices'][:,:,0]+base[:,None]).T
    rel=b['rel'];pos=b['pos'];logit=b['logit'].clip(-12,12)
    neg=polarity(X,learn)
    def child(sel):
        return np.minimum(2,np.bincount(gov[sel&~root],minlength=n))
    def is_rel(s):return rel==classes['rel'].index(s)
    def cp(s):return pos==classes['pos'].index(s)
    def fid(s):return tags==g['tags'].index(s)
    ns=child(is_rel('nsubj'));ob=child(is_rel('obj'))
    aux=child(is_rel('aux'));adv=child(is_rel('advmod'))
    inv=child(is_rel('aux')&(at<sub[gov]))
    sx=(gov[sub]==at)&is_rel('nsubj')[sub]
    ox=(gov[obj]==at)&is_rel('obj')[obj]
    # Independent check on children with both expected labels and correct governor.
    for label,selected,agree in [('nsubj',sub,sx),('obj',obj,ox)]:
        kids=at[is_rel(label)&~root]
        verified=np.zeros(n,bool)
        verified[gov[kids][selected[gov[kids]]==kids]]=True
        assert np.array_equal(verified,agree)
    before=child(neg&(at<gov))
    verb=cp('VERB');vb=fid('VB');md=fid('MD')
    cols=[logit/5,logit>0,logit>1.09861,(logit/6)**2,verb,vb,cp('AUX'),md,
          root,is_rel('root'),ns==1,ob==1,sx,ox,sx&ox,sx&ox&verb,
          sx&ox&vb,(ns==1)&(ob==1),aux>0,inv>0,adv>0,before>0,
          (aux>0)&(ob==1),(inv>0)&(ob==1),(inv>0)&(ns==1)&(ob==1),
          (inv>0)&(before>0),(before>0)&(ob==1),ox&(aux>0)&verb,
          sub<at,at<obj,sub==obj,neg[sub],neg[obj],verb[sub],verb[obj],
          cp('NOUN')[obj],cp('PROPN')[obj],cp('PROPN')[sub],cp('PRON')[sub],
          cp('NOUN')[sub],cp('PRON')[obj],is_rel('obl:unmarked')[obj],
          is_rel('nsubj')[sub],is_rel('obj')[obj],root&(inv>0),root&(ob==1),
          child(is_rel('case'))[obj]>0,child(is_rel('det'))[obj]>0,
          (at-sub)==1,(at-sub)==2,(at-sub)>4,(obj-at)==1,(obj-at)==2,(obj-at)>4]
    for d in (-2,-1,1,2):
        j=np.clip(at+d,0,n-1);ok=(ids[j]==ids)&(at+d==j)
        cols.extend([ok&m[j]for m in (vb,verb,md,neg,fid('DT'),fid('NNP'),fid('PRP'),fid('RB'))])
    for r in (0,1):
        gap=(b['scores'][:,r,0]-b['scores'][:,r,1]).clip(0,16)
        cols.extend([gap/8,gap>1,gap>3,gap>7])
    return np.column_stack(cols).astype('f')
