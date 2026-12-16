"""Frozen grammar readout used in the cardinal experiments. Extracted from V715."""
import math

def better(g,q,node):
    if not node:return []
    _,p,w,kids=node
    items=[((-1,p),[w])]+[((r,j),better(g,q,(r,j,u,k)))for r,j,u,k in sorted(kids)]
    n=len(items)
    if n<2:return [w]
    a=[v for v,z in items]
    prob=[[g.before(p,q,x,y)for y in a]for x in a]
    if n>9:order=sorted(range(n),key=lambda j:sum(row[j]for row in prob))
    else:
        v=[[math.log(x/(1-x))for x in row]for row in prob]
        dp=[(0.,())]
        for S in range(1,1<<n):
            best=None
            for j in range(n):
                if not S>>j&1:continue
                score,seq=dp[S^(1<<j)]
                val=score+sum(v[i][j]for i in seq)
                if best is None or val>best[0]+1e-10:best=(val,seq+(j,))
            dp.append(best)
        order=dp[-1][1]
    return [word for i in order for word in items[i][1]]
