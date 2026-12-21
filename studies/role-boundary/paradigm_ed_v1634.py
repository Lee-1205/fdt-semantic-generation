"""A verb may have noun-like fuzzy neighbours. Allow a lexical paradigm to
license a bare verb after an explicit past-negative operator between names."""
from triplet_ed_v1626 import rescue as prior
from joint_ed_v1612 import joint

def verbs(grammar):
    return {root for k,root in grammar['forms'].items() if k.endswith(('|VBD','|VBN','|VBG','|VBZ'))
            and 'v' in grammar['known'].get(root,[]) and k.split('|')[0]!=root}

def rescue(tags,roles,fn,avail,op,nominal,strong,votes,attested):
    f=prior(tags,roles,fn,avail,op,nominal,strong,votes)
    if f[0] is not None:return f
    end=len(tags)-int(bool(tags) and fn[-1]=='time')
    if end!=5 or fn[:5]!=['','do','not','',''] or tags[1]!='VBD' or tags[2]!='RB':return f
    if not attested[3] or not avail[3,0] or op[:5,:3].sum()!=1:return f
    if not all(nominal[i] and avail[i,0] and votes[i,0,0]>=6 for i in (0,4)):return f
    r=list(roles);p=list(tags)
    p[0]=p[4]='NNP';p[3]='VB'
    r[0]='nsubj';r[3]='root';r[4]='obj'
    repaired,_,_=joint(p,r,fn,avail,op,nominal,strong)
    if repaired is None:return f
    return repaired,{0:0,3:0,4:0},sum((a,b)!=(c,d)for a,b,c,d in zip(tags,roles,p,r))
