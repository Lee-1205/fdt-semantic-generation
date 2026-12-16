"""Pinned tokenizer and offline alignment. Gold syntax never enters inference."""
import os,sys,hashlib
from pathlib import Path
from bisect import bisect_left
from collections import Counter
P=Path(__file__).resolve().parents[1]
CACHE=P/'research/artifacts/ed_v778_dec16'
FILE=CACHE/'fb374d419588a4632f3f557e76b4b70aebbca790'
DIGEST='446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'
def tokenizer():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest()==DIGEST
    os.environ['TIKTOKEN_CACHE_DIR']=str(CACHE)
    sys.path.append(str(Path(sys.base_prefix)/'Lib/site-packages'))
    import tiktoken
    t=tiktoken.get_encoding('o200k_base')
    assert tiktoken.__version__=='0.13.0' and len(t._mergeable_ranks)==199998
    return t

def indices(text,parts):
    from text_ed_v598 import split
    # Last subword touching each original annotated word. Coincident endpoints are ambiguous.
    ends=[];k=0
    for part in parts:
        k+=len(part);ends.append(k)
    assert b''.join(parts)==text.encode()
    spans=[];cursor=0
    canon=text.replace('\u2019',"'").replace('\u2018',"'")
    for word in split(text):
        while cursor<len(text) and text[cursor].isspace():cursor+=1
        assert canon[cursor:cursor+len(word)]==word,(word,cursor)
        cursor+=len(word)
        spans.append(bisect_left(ends,len(text[:cursor].encode())))
    assert not canon[cursor:].strip()
    counts=Counter(spans)
    return [i if counts[i]==1 else -1 for i in spans]

def align(s,parts,row):
    idx=indices(s,parts)
    out=[[-1,-1,-1]for _ in parts]
    for i,(j,(h,r),tag) in enumerate(zip(idx,row['arcs'],row['tag'],strict=True)):
        if j<0 or h<0 or r<0 or not tag[0]:continue
        parent=0 if h==0 else idx[h-1]+1
        if h>0 and parent==0:parent=-1
        assert 0<=r<45 and 0<=tag[0]<18 and parent!=j+1
        out[j]=[parent,r,tag[0]]
    return out
