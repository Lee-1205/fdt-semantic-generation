"""Conservative grammar disambiguation plus an empirical reliability floor
for local subject–finite frames learned on the disjoint UD training documents."""
import numpy as np
from morph_ed_v1094 import propose
def refine(lines,o,t,g,index,guard):
    names=g['tags'];a=t.copy()
    # Resolve unknown titles in grammatical noun positions only.
    for i,line in enumerate(lines):
        if i%128==0:guard()
        for j,w in enumerate(line):
            k=o[i]+j;v=w.lower()
            if not w.isalpha():continue
            if j and names[a[k-1]]=='CD' and w.islower() and w.endswith('s'):
                stem=propose(w,'NNS',g)
                if v not in g['seen'] and stem!=v and stem in index and 'n'in g['known'].get(stem,[]):
                    a[k]=names.index('NNS')
            if not (w.istitle() and v not in g['seen'] and v in index and g['known'].get(v)==['n']):continue
            before=names[t[k-1]] if j else '.'
            after=names[t[k+1]] if j+1<len(line)else '.'
            if (after in ('VBG','VBP','VBD','VBZ','VBN','MD') and before in ('.',',','CC','IN',':','WRB'))or (
                before in ('VB','VBD','VBZ','VBP','VBG','VBN')and after in ('.',',','IN','CC',':')):
                a[k]=names.index('NNP')
        for j,w in enumerate(line):
            k=o[i]+j
            if not j or j+1>=len(line)or names[a[k]]!='VBN':continue
            if names[a[k-1]]not in ('NNP','PRP') or names[a[k+1]]not in ('NNP','DT','CD','PRP','NNS','NN'):continue
            if j>=2 and names[a[k-2]]not in ('CC','IN',',',':','WRB'):continue
            if w.endswith('ed') and 'v'in g['known'].get(propose(w,'VBD',g),[]):a[k]=names.index('VBD')
    return a
def frame(ix,t,o,labels):
    tags=np.array(labels)[t]
    r=np.searchsorted(o,ix,side='right')-1
    right=o[r+1]
    a=np.minimum(ix+1,len(t)-1);b=np.minimum(ix+2,len(t)-1)
    return (ix+2<right)&(ix-o[r]>=3)&np.isin(tags[a],['NNS','NNP','PRP','NN','NNPS'])&np.isin(tags[b],['VBD','VBP','VBZ','MD'])
