"""Punctuation-independent normalized exclusion, loaded before additional fit."""
import json
def shield(path):
    d=json.loads(path.read_bytes())
    a,b,c=[set(map(tuple,d[k])) for k in ('exact','windows','short')]
    def skip(seq):
        t=tuple(seq)
        if t in a:return True
        for i in range(len(t)-2):
            if t[i:i+3] in c or t[i:i+5] in b:return True
        return False
    return skip
