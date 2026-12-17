"""Factorial modal-frame check using morphology and the lexicon, with no answer or sentence IDs."""
def frame(lines,o,t,g,guard,names,verbs):
    out=t.copy();lbl=g['tags'];changes=[0,0,0]
    for i,s in enumerate(lines):
        if not i%100:guard()
        base=o[i];v=[lbl[k] for k in t[base:o[i+1]]]
        def title(j):
            x=s[j]
            return x.isalpha() and x.istitle() and x.lower() not in g['seen'] and g['known'].get(x.lower())==['n']
        def put(j,tag,kind):
            at=base+j
            if out[at]!=lbl.index(tag):
                changes[kind]+=1;out[at]=lbl.index(tag)
        for j,tag in enumerate(v):
            if tag!='MD' or j+1>=len(s):continue
            k=j+1
            while k<len(s)and k<=j+3 and v[k]=='RB'and s[k].islower():k+=1
            if k+1>=len(s)or k>j+4 or not s[k].islower():continue
            root=s[k]
            if not root.isalpha() or 'v'not in g['known'].get(root,[]):continue
            if g['forms'].get(root+'|VB',root)!=root:continue
            if names and j and title(j-1) and (j==1 or v[j-2]in ('CC',',',':','.')):put(j-1,'NNP',0)
            if names and title(k+1) and (k+2==len(s) or v[k+2]in ('IN','TO','.',',',':','CC')):put(k+1,'NNP',1)
            if verbs and (v[k+1]in ('DT','CD','PRP','NNP','NNPS') or title(k+1)):put(k,'VB',2)
    return out,changes
