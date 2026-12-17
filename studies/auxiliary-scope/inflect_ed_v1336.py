"""Keep title and inflection distinct. Fall back to a proper noun if the proposed
plural does not regenerate, with no known plural analysis or derivation."""
from morph_ed_v1094 import propose
from spelling_ed_v1120 import spelling
def repair(lines,o,t,g,index,edits,guard):
    labels=g['tags'];fixed=t.copy();stats=[0,0]
    changes={}
    for i,line in enumerate(lines):
        if i%128==0:guard()
        for j,x in enumerate(line):
            k=o[i]+j;w=x.lower()
            if not x.istitle() or not x.isalpha() or w in g['seen']or w not in index:continue
            modal=(j+1<len(line) and labels[t[k+1]]=='MD')
            obj=(j>0 and labels[t[k-1]]=='VB' and (j+1==len(line) or labels[t[k+1]]in ('.',',','CC',':')))
            if not (modal or obj):continue
            root=w[:-3]+'man'
            if w.endswith('men')and root in index and 'n'in g['known'].get(root,[])and spelling(root,labels.index('NNS'),edits)==w:
                fixed[k]=labels.index('NNS');changes[w+'|NNS']=root;stats[1]+=1;continue
            if labels[t[k]]!='NNS':continue
            lemma=propose(w,'NNS',g)
            unsupported=lemma not in index and lemma not in g['seen'] and 'n'not in g['known'].get(lemma,[]) and not g['irregular'].get(w+'|n')
            inconsistent=lemma==w and not w.endswith('s')and spelling(lemma,int(t[k]),edits)!=w
            if unsupported or inconsistent:
                fixed[k]=labels.index('NNP');stats[0]+=1
    return fixed,changes,stats
