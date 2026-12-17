"""One optional measure at the start of a clause. Resolve composition in the
encoder; leave no part of that measure in the core verb's surface arguments."""
import numpy as np
def chain(h,o,tags,g,labels,rel,parent):
    pos=np.asarray(g['tags'])[tags]
    for j,(s,a,v,b)in enumerate(h):
        if v>=b:continue
        l=o[s];i=v-1
        while i>=l and pos[i]in ('RB','MD'):i-=1
        if i<l+6 or pos[i-1]!=',' or pos[i]not in ('NNP','NN','PRP','NNS'):continue
        modal=(pos[i+1]=='MD' and parent[i+1]+l==v and labels[rel[i+1]]=='aux')
        agreed=(i==a and modal and pos[i]=='NNP' and labels[rel[v]]=='root')
        if parent[i]+l!=v or not (labels[rel[i]]=='nsubj' or agreed):continue
        u=i-6
        if u>l and pos[u-1]not in (',',':','.'):continue
        if pos[u]not in ('DT','CD')or pos[u+1]not in ('NN','NNS'):continue
        if pos[u+2]!='IN'or pos[u+3]!='DT'or pos[u+4]not in ('NN','NNS','NNP'):continue
        # The projections have independent root decisions. Handle a disconnected
        # measured noun with a second finite root only if the internal arcs,
        # nominal subject, clause boundary, and modal link all agree.
        detached=(parent[u+1]==-1 and labels[rel[u+1]]=='root' and (parent[v]==-1 or (agreed and parent[v]+l==u+1))
                  and labels[rel[v]]=='root' and labels[rel[u]]=='nummod'
                  and parent[u+4]+l==u+1 and pos[i+1]=='MD' and parent[i+1]+l==v
                  and labels[rel[u+2]]=='case' and parent[u+3]+l==u+4)
        if not (parent[u]+l==u+1 and (parent[u+1]+l==v or detached) and parent[u+2]+l==u+4 and parent[u+4]+l in (v,u+1)):continue
        if a!=i and a!=u+1:continue
        # If the verb points to the measured noun, reroot BEFORE redirecting it.
        if parent[v]+l in (u+1,u+4):
            if not agreed:continue
            parent[v]=-1
        h[j,1]=i
        rel[i]=labels.index('nsubj')
        # Transfer the measure to its phrase and canonicalize the dependency.
        parent[u+1]=u+4-l;rel[u+1]=labels.index('nmod:unmarked')
        parent[u+4]=v-l;rel[u+4]=labels.index('obl')
