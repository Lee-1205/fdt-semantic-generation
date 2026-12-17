"""Infer auxiliary morphology before D. An independent surface bit has no lexical identity."""
import numpy as np
def flat(s):return s.lower().replace('\u2019',"'").replace('\u2018',"'")
def compose(z,a,lines,table,rules,guard):
    w=[flat(x) for row in lines for x in row]
    assert len(w)==a['o'][-1]
    tag=rules['tags'];bank=rules['root']
    mat=z['P'].copy();extra=z['backup'].copy();n=len(mat)
    short=np.zeros(n,bool);accept=np.zeros(n,bool)
    tags=a['tags']
    for j,(l,r)in enumerate(zip(z['offset'],z['offset'][1:])):
        if j%100==0:guard()
        v=a['site'][l+1]
        for k in range(l+3,r):
            if z['kind'][k] not in (13,14):continue
            u=a['site'][k];key=w[u]+'|'+tag[tags[u]]
            info=rules['index'].get(key+'|'+tag[tags[v]],rules['index'].get(key))
            if info is None:continue
            lemma,t=info[0].split('|')
            # The admitted class is typed; no string, answer ID, example or position leaves here.
            mat[k,:192]=table[bank.index(lemma)]
            mat[k,192:]=0;mat[k,192+tag.index(t)]=1
            extra[k]=0;short[k]=w[u].startswith("'");accept[k]=True
    # Variable spelling of contracted negation is already recorded by V1189.
    # Preserve the conceptual form separately from style, including ca/wo before n't.
    return dict(z,P=mat,backup=extra),dict(short=short),accept
