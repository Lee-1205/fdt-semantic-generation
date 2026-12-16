"""Independent sentence packets with restricted cardinal values and no copy memory."""
import re
from text_ed_v598 import split,norm
def boundaries(text):
    # English sentences separated by whitespace. Common titles and initials are internal.
    parts=[];start=0
    for m in re.finditer(r'[.?!]+(?=\s+|$)',text):
        if m[0]=='.' and re.search(r'(?i)\b(?:mr|mrs|ms|dr|prof|st|jr|sr|[a-z])$',text[:m.start()]):continue
        part=text[start:m.end()].strip()
        if part:parts.append(part)
        start=m.end()
    last=text[start:].strip()
    if last:parts.append(last)
    return parts

def represent(text,meta,vec):
    from cardinal_ed_v724 import permitted,identifier_guard,pack
    from graph_ed_v604 import tree
    # Do not treat hyphenated, dated, serial, currency or decimal forms as one quantity.
    pending={len(c[4])+1:c[2] for c in permitted(text) if c[3].isascii() and c[3].isdigit()}
    if pending and identifier_guard(text,pending,meta):
        packet,_=pack(meta,vec,pending,scope=True)
        if packet:return packet
    if not vec:return meta['question'],None
    return tree(meta['heads'],meta['types'],meta['pos'],[(0,v)for v in vec],meta['question'])

def realize(packet,lookup,vocab,grammar):
    from cardinal_ed_v724 import english
    q,g=packet
    def walk(n):
        r,p,(tag,v),children=n
        if tag==1:
            assert type(v)is int and 0<=v<=9999 and r==12 and p==10
            word=english(v)
        else:
            assert tag==0 and type(v)is bytes
            i=lookup[v][1];word=vocab[i] if i is not None else '?'
        return r,p,word,tuple(sorted(walk(c)for c in children))
    return ' '.join(grammar.realize((q,walk(g)))).replace(" n't","n't").replace(" '","'") if g else ''
