"""Fuzzy graph transport. The packet strips order, source strings and occurrence IDs."""
TYPES="root nsubj nsubj:pass obj iobj csubj cop aux aux:pass neg advmod amod nummod case det compound compound:prt obl obl:agent obl:unmarked nmod nmod:poss nmod:unmarked conj cc mark advcl acl acl:relcl ccomp xcomp parataxis appos expl fixed flat discourse goeswith list vocative reparandum punct orphan dep dislocated".split()
def tree(heads,rels,postags,values,question):
    # Canonical order is intrinsic to each labelled subtree (no insertion-order tie).
    from collections import defaultdict
    nodes=defaultdict(list)
    for i,k in enumerate(heads,1):nodes[k].append(i)
    def make(j):
        children=tuple(sorted(make(c) for c in nodes[j]))
        return (rels[j-1],postags[j-1],values[j-1],children)
    assert len(nodes[0])==1
    return (question,make(nodes[0][0]))
def describe_node(u):
    return u[0],u[1]
class Grammar:
    """Fit clause-local precedence on training labels. No use of the dev token order."""
    def __init__(self,train):
        from collections import Counter,defaultdict
        self.pairs=Counter()
        for r in train:
            arcs=r['arcs'];pos=[a[0]for a in r['tag']]
            children=defaultdict(list)
            for dep,(head,rel) in enumerate(arcs,1):
                if head>0 and TYPES[rel]!='punct':
                    children[head].append((dep,(rel,pos[dep-1])))
            for h,group in children.items():
                group.append((h,(-1,pos[h-1])))
                parent=pos[h-1];q=bool(r['bits'][2])
                for j,a in group:
                    for k,b in group:
                        if j<k:
                            self.pairs.update(self.keys(parent,q,a,b))
    @staticmethod
    def keys(p,q,a,b):
        return [(a[0],b[0]),(p,a[0],b[0]),(p,q,a[0],b[0]),(p,q,a,b)]
    def before(self,p,q,a,b):
        score=.5
        for u,v,k in zip(self.keys(p,q,a,b),self.keys(p,q,b,a),(1,6,12,12)):
            left=self.pairs[u];right=self.pairs[v]
            score=(left+k*score)/(left+right+k)
        return score
    def realize(self,packet):
        q,root=packet
        def walk(node):
            rel,p,word,children=node
            # Canonicalize to prevent a hidden ordering channel even when the caller permutes siblings.
            kids=sorted(children)
            group=[((-1,p),[word])]+[(describe_node(c),walk(c))for c in kids]
            ranks=[sum(self.before(p,q,b,a)for b,_ in group)for a,_ in group]
            return [w for i in sorted(range(len(group)),key=ranks.__getitem__)for w in group[i][1]]
        return walk(root)
