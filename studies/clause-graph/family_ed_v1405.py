from morph_ed_v1094 import propose,family
from spelling_ed_v1120 import spelling
from collections import defaultdict

def setup(g,edit):
    inv=defaultdict(set)
    for k,items in g['irregular'].items():
        if k.endswith('|n')and len(items)==1 and k[:-2]!=items[0] and k[:-2].isalpha():
            inv[items[0]].add(k[:-2])
    return {w:next(iter(forms))for w,forms in inv.items()if len(forms)==1},{(j,w):(l,a)for j,w,l,a,_,_ in edit['edits']}

def recover(root,tag,tags,tools):
    if tag=='NNS' and root in tools[0]:return tools[0][root]
    return spelling(root,tags.index(tag),tools[1]) if tag not in ('NN','VB') else root

def parts(w,t,g,index,tools):
    if not w.isascii() or not w.isalpha() or t in ('NNP','NNPS'):return
    def possible(x,nominal):
        if x+'|n' in g['irregular']:opts=['NNS']
        elif x.endswith('ing'):opts=['VBG']
        elif x.endswith('ed'):opts=['VBD'if t=='VBD'else'VBN']
        elif t=='VBZ'and not nominal:opts=['VBZ']
        elif nominal or t in ('NN','NNS'):opts=['NNS']
        else:return
        for tag in opts:
            a=propose(x,tag,g)
            if a==x or a not in index or family(tag)not in g['known'].get(a,[]):continue
            if recover(a,tag,g['tags'],tools)==x:yield a,tag
    q=set(possible(w,False))
    if len(q)==1:return None,*next(iter(q))
    if q or t not in ('NN','NNS','VBG','JJ'):return
    pairs=set()
    def accepted(a):return len(a)>=4 and g['seen'].get(a,[0]*len(g['tags']))[g['tags'].index('NN')]>=2
    for j in range(4,len(w)-3):
        left,right=w[:j],w[j:]
        if not accepted(left) or left not in index or 'n'not in g['known'].get(left,[]):continue
        if accepted(right) and right in index and 'n'in g['known'].get(right,[]):pairs.add((left,right,'NN'))
        for r,tag in possible(right,True):
            if accepted(r):pairs.add((left,r,tag))
    if len(pairs)==1:return next(iter(pairs))
