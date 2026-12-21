"""Resolve plural versus third-person singular ambiguity with a competing finite parse.
Only the encoder applies this rule; no subject or object keys reach the output reader."""
from morph_ed_v1094 import propose
def finite_candidate(lines,o,t,g,index,guard):
    tags=g['tags'];r=t.copy()
    for i,s in enumerate(lines):
        if not i%200:guard()
        for j in range(1,len(s)-2):
            q=o[i]+j;w=s[j]
            if tags[t[q]] not in ('NNS','NN')or not w.islower() or not w.endswith('s'):continue
            name=s[j-1]
            rare_title=(j>1 and name.istitle() and name.lower() not in g['seen'] and name.lower() in index
                        and g['known'].get(name.lower())==['n'] and tags[t[q-1]] in ('VBG','VBN','RB','JJ'))
            if tags[t[q-1]] not in ('NNP','NN','PRP') and not rare_title:continue
            if j>1 and tags[t[q-2]]not in ('CC','IN','WRB',',',':'):continue
            # Require an identifiable start to the following noun phrase.
            if tags[t[q+1]] not in ('DT','CD','PRP$') or tags[t[q+2]]not in ('NN','NNS','JJ','NNP'):continue
            if j+3<len(s) and tags[t[q+3]]in ('VBZ','MD','VBD','VBP','VBN','VBG'):continue
            lemma=propose(w,'VBZ',g)
            if lemma!=w and lemma in index and 'v'in g['known'].get(lemma,[]):
                r[q]=tags.index('VBZ')
                if rare_title:r[q-1]=tags.index('NNP')
    return r
