"""Frozen numerical input representation across all words. No target, task vocabulary or task-specific recognition rules."""
from contexts_ed_v998 import local,vote
from field_ed_v1005 import combine,read
from carrier_ed_v1008 import xfer
import numpy as np
def encode(lines,lookup,t,g,d,b,guard,codec,table,width=32):
    import re
    units=[re.findall('[A-Za-z]+|[^\\sA-Za-z]',s)for s in lines]
    assert all(''.join(q)==''.join(p.split())for q,p in zip(units,lines))
    words=[[lookup.get(q.lower(),1)for q in u]for u in units]
    o=np.r_[0,np.cumsum(list(map(len,words)))]
    x=np.concatenate(words)
    assert (x>1).all() and max(np.diff(o))<=width and width<=512
    idx=np.arange(len(x))
    z=local(x,o,idx,t['lex'],t['w'],guard)
    counts=np.diff(g['ext'])[x];ptr=np.r_[0,np.cumsum(counts)]
    site=np.repeat(idx,counts)
    h=g['more'][g['ext'][x[site]]+np.arange(len(site))-ptr[site]]
    # Minimal prior. No previous dev score, no retriever, no truncation by task class.
    pr=np.sqrt(.25+t['count8'][h]).astype('f')
    post=vote(z,ptr,h,pr,t['fit8'],t['count8'],guard)
    emb=d['normal_emb']
    v=combine(x,o,ptr,h,post,emb,d['normal_key'],guard)
    grp=xfer(b['graph'],b['usage'],h,ptr,v,guard)
    domain=read(x,o,idx,emb,guard)
    # Pool BPE keys with a single leading blank for lexical items, independently of their role.
    # The punctuation embedding carries no manually assigned boundary label.
    keys=[w for u in units for w in u]
    by_word={}
    for q in set(keys):
        form=(' 'if q.isalpha() else '')+q
        a=codec.encode_ordinary(form)
        assert codec.decode(a)==form
        v0=table[a].mean(0)
        by_word[q]=v0/max(1.e-6,float(np.linalg.norm(v0)))
    vec=np.stack([by_word[w]for w in keys])
    feature=np.column_stack([t['lex'][x],grp,domain,vec])
    assert np.isfinite(feature).all()and (np.linalg.norm(feature[:,-128:],axis=1)>.99).all()
    assert np.allclose(np.bincount(site,weights=v,minlength=len(x)),counts>0,atol=2.e-6)
    out=np.zeros((len(lines),width,516),'e')
    row=np.repeat(np.arange(len(lines)),np.diff(o))
    out[row,idx-o[row]]=feature
    return out
