"""Projected role binding for closed quotation, polarity and tense. No targets at inference."""
import numpy as np
from detail_ed_v1507 import extend
from morph_ed_v1094 import propose

def restore_head(raw,a,g,rows):
    z=rows.copy()
    tags=np.array(g['tags'])[a.g]
    for i,(_,_,_,_,v,o) in enumerate(z):
        if o==v+3 and o+2<a.ub[o] and raw[v+1]==raw[o+1]=='"' and tags[v+2]in ('JJ','NN','NNP') and tags[o]in ('NN','NNP') and tags[o+2]in ('NN','NNP','NNS'):
            z[i,5]+=2
    return z

def grammar(x,audit,lines,a,g,index,codes,B,loan,keys,ops,guard):
    from lexical_ed_v1166 import lookup
    from residual_ed_v1165 import project
    y=extend(x,audit,lines,a,g,index,codes,B,loan,keys,ops,guard)
    tags=g['tags'];tag=np.array(tags)[a.g];eye=np.eye(49,dtype='f')
    raw=[w.lower()for s in lines for w in s];N=len(audit['rows'])
    degree=np.zeros((N,2,241),'f')
    # finite[clause]=0 unsupported/ordinary, 1 present, 2 third-person, 3 past.
    finite=np.zeros((N,2),'i1');invalid=np.zeros(N,'?')
    def vector(j):
        key=propose(raw[j],tag[j],g)
        return concept(key,tag[j])
    def concept(key,t):
        if key not in index:return None
        j=index[key]
        return np.r_[project(codes['address'][[j]],codes['mass'][[j]],B,guard)[0],eye[tags.index(t)]]
    for i,(u,p,k,s,q,r) in enumerate(audit['rows']):
        guard()
        picks=audit['fields'][audit['fields'][:,0]==i]
        held=set(audit['rows'][i])|set(picks[:,-1])
        gap=set(range(min(held),r+1))-held
        if not audit['flags'][i,[0,1,3]].any():
            if gap=={u+1,u+2}and p==u+3 and tag[u+1]=='IN' and tag[u+2]in ('NN','NNS','NNP'):
                v=[vector(j)for j in (u+1,u+2)]
                if all(z is not None for z in v):y['pp'][i,[0,2]]=v;y['overflow'][i]=False
            if r==q+4 and gap=={q+1,q+2}and tag[q+1]=='DT'and tag[q+2]=='RB'and tag[q+3]=='JJ'and not y['recipient'][i].any()and not y['qualifier'][i].any():
                v=[vector(j)for j in (q+1,q+2)]
                if all(z is not None for z in v):degree[i]=v;y['overflow'][i]=False
        # No interrogative root recovered through a missing context projection in a nominal role.
        # A determiner alone cannot serve as a finite clause's agent before a bare participle.
        if tag[s] in ('DT','PDT') and tag[q]=='VBG' and not y['extra'][i,4,0].any():invalid[i]=True
        for role,h in [(0,u),(3,s),(5,r)]:
            if y['context'][i,role*7+3] and tag[h] not in ('NN','NNP','NNS','NNPS','PRP'):invalid[i]=True
            if tag[h]!='NNS' or raw[h]+'|NNS' in g['forms']:continue
            key=propose(raw[h],'NNS',g)
            if 'n'not in g['known'].get(key,[])or key not in index:continue
            plural=(key[:-1]+'ies' if key.endswith('y') and key[-2] not in 'aeiou' else key+('es' if key.endswith(('s','x','z','ch','sh')) else 's'))
            if plural==raw[h]:
                y['core'][i,role]=concept(key,'NN')
                y['plural'][i,role*7+3]=True
        for side,h in enumerate((p,q)):
            j=1+3*side
            if y['prefix'][i,side].any()or y['context'][i,7*j+3]:continue
            main=propose(raw[h],tag[h],g)
            if main in ('be','do','have') or main not in index:continue
            left=picks[(picks[:,1]==j)&(picks[:,2]==0)]
            # Merge a single supporting do into the finite tense if negation is licensed.
            if len(left):
                if len(left)!=1 or not y['negative'][i,side,0]or tag[h]not in ('VB','VBP'):continue
                aux=left[0,-1];tense={'did':3,'does':2,'do':1}.get(raw[aux])
                if not tense or raw[h]!=main:continue
                y['extra'][i,j,0]=0
            else:
                if tag[h]not in ('VBP','VBZ','VB','VBD','VBN'):continue
                tense={'VBD':3,'VBN':3,'VBZ':2}.get(tag[h],1)
                if main==raw[h] and raw[h]+'|VB'in g['forms']and raw[h]+'|VBD'not in g['forms']:tense=1
                key={1:'VBP',2:'VBZ',3:'VBD'}[tense]
                if not ((tense==1 and main==raw[h]) or g['forms'].get(raw[h]+'|'+key)==main):continue
            finite[i,side]=tense
            y['core'][i,j]=concept(main,'VB')
    y['overflow']|=invalid
    return dict(y,degree=degree,finite=finite),invalid
