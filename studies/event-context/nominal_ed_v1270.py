"""Resolve unused noun families only in bounded nominal positions. No word-specific rules."""
def nominal(lines,o,t,g,guard):
    lbl=g['tags'];out=t.copy();count=[0,0]
    for i,line in enumerate(lines):
        if i%128==0:guard()
        seq=[lbl[k]for k in t[o[i]:o[i+1]]]
        for j,x in enumerate(line):
            if not j or seq[j] not in ('JJ','VBD','VBN','VB','VBG','RB') or not x.isalpha():continue
            w=x.lower()
            if w in g['seen'] or g['known'].get(w)!=['n']:continue
            after=seq[j+1] if j+1<len(seq) else '.'
            if after not in ('IN','TO','.',',',':','CC'):continue
            if j>=2 and seq[j-2]in ('IN','TO') and seq[j-1]=='DT' and x.islower():
                out[o[i]+j]=lbl.index('NN');count[0]+=1
            elif seq[j-1]=='VB'and x.istitle() and 'MD'in seq[max(0,j-5):j]:
                out[o[i]+j]=lbl.index('NNP');count[1]+=1
    return out,count
