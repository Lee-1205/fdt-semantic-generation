"""One-way and symmetric modifier assignment using only the encoder's own predictions."""
from scope_ed_v727 import Scope,features,trial_pairs,apply as forward
def apply(meta,scored,mode):
    if mode!='both':return forward(meta,scored,mode)
    z=forward(meta,scored,'learned')
    ids=meta['ids'];pos=meta['pos'];rel=meta['types'];h=z['heads']
    # Move only a terminal adverb on the subject's number up to its own governing verb.
    # Never cross an additional clause. Only one quantity candidate per modifier.
    for a,i,prob in scored:
        if prob>.40 or sum(aa==a for aa,ii,p in scored)!=1:continue
        j=ids.index(a);k=ids.index(i)
        if j+1 in h or h[j]!=k+1 or pos[j]!=4 or rel[j]!=10:continue
        if pos[k]!=10 or rel[k]!=12 or not h[k]:continue
        subject=h[k]-1
        if pos[subject]!=1 or rel[subject]not in (1,2)or not h[subject]:continue
        verb=h[subject]-1
        if pos[verb]!=6:continue
        h[j]=verb+1
    return z
