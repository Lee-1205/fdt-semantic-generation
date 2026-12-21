"""Bounded projected clause graph. Split subordinate copular events from the content backbone.
Only categorical dependency evidence, train operator statistics and predicted POS at decomposition.
"""
import numpy as np
from lexical_ed_v1166 import lookup

def segment(lines,a,g,marks):
    G=np.asarray(g['tags'])[a.g];groups={};x=[]
    for t,row in enumerate(lines):
        tags=G[a.o[t]:a.o[t+1]]
        view=row;pieces=[]
        for start in range(2,len(row)-7):
            if tags[start-1]not in ('IN','WDT','WRB') or row[start].lower()not in marks:continue
            cursor=start;seq=[]
            while cursor+5<len(row)and row[cursor].lower()in marks:
                stop=cursor+1;chunk=[]
                while stop+3<len(row):
                    if tags[stop]not in ('DT','PRP$') or tags[stop+1]not in ('NN','NNP') or row[stop+2].lower() not in ('is','was') or tags[stop+3] not in ('JJ','NN','NNP','RB','VBN','VBD'):break
                    chunk.append((stop,stop+1,stop+2,stop+3));stop+=4
                    if stop<len(row)and tags[stop]=='CC'and len(chunk)<2:stop+=1;continue
                    break
                if not chunk or stop>=len(row)or row[stop]!=',' or stop!=chunk[-1][-1]+1:break
                seq.append((cursor,chunk));cursor=stop+1
            if seq and cursor+3<len(row):
                view=row[:start]+row[cursor:];pieces=seq
                groups[t]=(start,cursor,pieces);break
        x.append(view)
    return x,groups

def attach(message,views,info,origin,oa,va,rows,g,index,code,B,guard):
    n=len(rows)
    # Frame = linker, two typed copular predicates (determiner, actor, copula, attribute), join relation.
    full=lookup(origin,oa.g,g,index,code,B,guard)
    V=np.column_stack([full,np.eye(49,dtype='f')[oa.g]])
    G=np.asarray(g['tags'])[oa.g]
    events=[];refs=[];counts=[];prev=None
    extensions=np.zeros((n,3,241),'f')
    for j,row in enumerate(rows):
        s=va.s[row[2]];off=oa.o[s];k=row[2]-va.o[s];delta=0
        if s in info:
            start,end,seq=info[s];delta=end-start
            if start!=k+1:message['overflow'][j]=True;continue
            for opener,b in seq:
                ev=np.zeros((10,241),'f')
                ev[0]=V[off+opener]
                for h,(det,actor,cop,prop)in enumerate(b):
                    ev[1+4*h:5+4*h]=V[off+np.array([det,actor,cop,prop])]
                    if h:ev[9]=V[off+det-1]
                if refs and refs[-1]==j and np.array_equal(prev,ev):
                    counts[-1]+=1
                else:events.append(ev);refs.append(j);counts.append(1)
                prev=ev
        a=off+row[-1]-va.o[s]+delta+1
        if a+2<oa.o[s+1] and G[a] in ('IN','TO') and G[a+1]=='CD' and G[a+2] in ('NN','NNS'):
            # Encode case, amount and governed noun, separately from transferred object.
            extensions[j]=V[[a,a+1,a+2]]
    return dict(**message,modifier=extensions,sub=np.asarray(events,dtype='f').reshape(-1,10,241),
                owner=np.asarray(refs,'i'),repeat=np.asarray(counts,'i'))
