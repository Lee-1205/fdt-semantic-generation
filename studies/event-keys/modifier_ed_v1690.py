"""Evidence for resolving a proper-name analysis inside a quantified noun phrase."""
from joint_ed_v1612 import joint as fallback

def permits(grammar,lex):
    indices=[grammar['tags'].index(t) for t in ('JJ','JJR','JJS','NN')]
    return [sum(h[j] for j in indices)>0 if (h:=grammar['seen'].get(w)) else False for w in lex]

def joint(tags,rel,fn,avail,op,nom,strong,number,syntax,allow):
    prev=fallback(tags,rel,fn,avail,op,nom,strong,number,syntax)
    if prev[0] or not(number and syntax):return prev
    # The only added construction is [the NUM MOD NNS]. Preserve the guard
    # against conjunctions, embedded operators, incorrect number and modality.
    possible=[i for i in range(2,len(tags)-1) if tags[i]=='NNP' and allow[i] and avail[i,0]
              and op[i-1,5] and avail[i+1,2] and fn[i-2]=='article'
              and not any(fn[k] for k in (i-1,i,i+1))]
    if len(possible)!=1:return prev
    i=possible[0]
    t=list(tags);t[i]='JJ'
    f,changes,edits=fallback(t,rel,fn,avail,op,nom,strong,number,syntax)
    if f is None or (f.modifier,f.patient,f.number)!=(i,i+1,i-1):return prev
    changes[i]=0
    return f,changes,edits+1
