"""Prepare post-hoc training/scoring annotations only; never imported by the reader."""
import re
from pathlib import Path
import numpy as np

def extract(part,docs,words,guard):
    seq=0;at=0;hits=[];labels=[]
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
                hits.append([seq]+[at+int(v[0])-1 for v in slot])
                labels.append([v[1].lower()for v in slot])
        seq+=1;at+=len(rows)
    assert seq==len(words)
    return np.array(hits,'i'),labels
