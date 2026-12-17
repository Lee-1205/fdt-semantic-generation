"""Prepare post-hoc training/scoring annotations only; never imported by the reader."""
import re
from pathlib import Path
import numpy as np

def mutation(part,docs,words,guard):
    seq=0;at=0;hits=[];labels=[];changed=[]
    p=Path('research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-'+part+'.conllu')
    for block in p.read_text(encoding='utf8').split('\n\n'):
        if not block.strip() or seq==len(words):continue
        doc=re.search('^# sent_id = (.+)$',block,re.M)[1].rsplit('-',1)[0]
        rows=[t.split('\t')for t in block.splitlines()if t.split('\t')[0].isdigit()]
        if docs[seq]!=doc or [r[1]for r in rows]!=words[seq]:continue
        if seq%128==0:guard()
        assert all(int(v[0])==j+1 for j,v in enumerate(rows))
        for r in rows:
            if r[3]!='VERB':continue
            left=[u for u in rows if u[6]==r[0] and u[7]=='nsubj']
            right=[u for u in rows if u[6]==r[0] and u[7]=='obj']
            if len(left)==len(right)==1:
                slot=[left[0],r,right[0]]
                # Move two unmodified noun heads with the same fine tag. Inflection stays fixed.
                if left[0][4] not in ('NN','NNS','NNP','NNPS') or left[0][4]!=right[0][4]:continue
                if not all(e[1].isascii() and e[1].isalpha() for e in slot):continue
                if left[0][1].lower()==right[0][1].lower():continue
                pos=[int(v[0])-1 for v in slot]
                line=list(words[seq]);i,_,j=pos
                line[i],line[j]=line[j],line[i]
                assert sum(x!=y for x,y in zip(line,words[seq]))==2
                changed.append(line)
                hits.append([seq]+pos)
                labels.append([v[1].lower()for v in slot])
        seq+=1;at+=len(rows)
    assert seq==len(words)
    return np.asarray(hits,dtype='i').reshape(-1,4),labels,changed
