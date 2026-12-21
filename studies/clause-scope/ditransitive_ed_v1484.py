"""V1484. Recover a transferred item only with evidence on both sides of a recipient. No gold arcs."""
import numpy as np
from lexical_ed_v1166 import lookup

def repair(lines,a,rows,g,index,code,B,evidence,guard,temporal_words):
    P=lookup(lines,a.g,g,index,code,B,guard)
    tags=np.asarray(g['tags'])[a.g]
    updates=rows.copy();status=np.zeros(len(rows),'i1')
    for i,(_,_,_,_,q,r) in enumerate(rows):
        if i%64==0:guard()
        if r!=q+1 or tags[r]!='PRP':continue
        if np.max(evidence['verbs']@P[q])<.999:continue
        stop=a.ub[q];j=r+1
        if j>=stop:continue
        if tags[j] in ('IN','RB','RBR'):
            if j+1>=stop or tags[j+1]!='CD':continue
            j+=1
        if tags[j]not in ('CD','DT','PRP$','JJ'):continue
        while j<min(stop,r+5) and tags[j] in ('CD','DT','PRP$','JJ','JJR'):j+=1
        if j>=stop or j>=r+5 or tags[j]not in ('NN','NNS'):continue
        status[i]=1
        if np.max(evidence['themes']@P[j])<.999:continue
        if j+1<stop and tags[j+1] in ('NN','NNS','NNP','POS'):
            if lines[a.s[j]][j+1-a.lb[j]].lower() not in temporal_words:continue
        updates[i,5]=j;status[i]=2
    return updates,status
