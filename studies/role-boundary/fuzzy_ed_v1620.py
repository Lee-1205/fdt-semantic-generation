"""Only rescue rejected event frames. Fuzzy votes have no reference to sentence labels."""
from joint_ed_v1612 import joint as original
def rescue(tags, roles, fn, avail, op, nominal, strong, votes):
    # votes[slot, candidate (base, past, plural), class (proper, adjective, verb, common)]
    if len(tags)<3:return None,{},0
    p=list(tags);ev=strong.copy()
    ev[:,0] |= votes[:,0,0]>=6
    ev[:,1] |= votes[:,1,2]>=6
    # Don't move a determiner into an argument slot when it has a function word marker.
    for j in range(len(p)):
        if fn[j] or op[j].any():ev[j]=strong[j]
        # Only change the inferred tag in cardinal + descriptor + inflected noun.
        if (j>0 and j+1<len(p) and p[j]=='NNP' and op[j-1,5] and avail[j+1,2]
            and not fn[j] and not op[j].any() and votes[j,0,1]>4):
            p[j]='JJ'
    return original(p, roles, fn, avail, op, nominal, ev)
