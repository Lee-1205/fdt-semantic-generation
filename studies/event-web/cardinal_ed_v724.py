"""Cardinal concept channel. One integer value, never digit or byte sequences.
No instance lookup at inference. Form analysis, contextual prediction, then syntax.
"""
import re,hashlib,math,struct
import torch
from torch import nn
from text_ed_v598 import norm,split
from graph_ed_v604 import tree
SMALL='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS=['','']+'twenty thirty forty fifty sixty seventy eighty ninety'.split()
VALUE={w:i for i,w in enumerate(SMALL)}|{w:i*10 for i,w in enumerate(TENS)if w}
MULT=set('hundred thousand million billion trillion dozen'.split())
def english(v):
    if type(v)!=int or not 0<=v<10000:raise ValueError('outside cardinal contract')
    if v<20:return SMALL[v]
    if v<100:
        q,r=divmod(v,10);return TENS[q]+('-'+SMALL[r]if r else '')
    d=1000 if v>=1000 else 100
    q,r=divmod(v,d)
    return SMALL[q]+(' thousand'if d==1000 else ' hundred')+(' '+english(r)if r else '')
def cardinal(s):
    if re.fullmatch(r'0|[1-9][0-9]{0,3}|[1-9],[0-9]{3}',s):return int(s.replace(',',''))
    a=s.lower().replace('-',' ').split()
    n=0
    for i,w in enumerate(a):
        if w in ('thousand','hundred'):
            if i==0 or a[i-1]not in SMALL[1:10]:return
            n+=(1000 if w=='thousand'else 100)*VALUE[a[i-1]]
        elif w in VALUE:
            if i+1==len(a)or a[i+1]not in ('thousand','hundred'):n+=VALUE[w]
        elif w!='and':return
    if not 0<=n<10000:return
    canonical=english(n)
    variants=[canonical,canonical.replace('hundred ','hundred and ')]
    if n>=1000 and 0<n%1000<100:variants.append(canonical.replace('thousand ','thousand and '))
    if any(s.lower() in (u,u.replace('-',' ')) for u in variants):return n
def spans(x,broader=False):
    # Greedy grammatical recognition with compound, range, reference and identity abstention.
    atoms=r'(?:'+'|'.join([*VALUE,'thousand','hundred'])+r')'
    pattern=r"(?<![\w])(?:[0-9]+(?:,[0-9]{3})*|"+atoms+r"(?:(?: |\-)(?:and |)"+atoms+r")*)(?!\w)"
    for m in re.finditer(pattern,x,re.I):
        token=m[0];num=cardinal(token)
        if num is None:continue
        if m.start() and not x[m.start()-1].isspace():continue
        left=x[:m.start()];right=x[m.end():]
        L=split(left);R=split(right)
        if not R or not R[0].isalpha() or not right[0].isspace():continue
        u=norm(L[-1]) if L else '';v=norm(R[0])
        if v in MULT or v in VALUE or u in MULT or u in VALUE:continue
        if left.endswith(('.','/','-','+','$','%','#','£','€','@',':','−','—','–')):continue
        if re.search(r'(?i)\d\s+(through|to|and|or|by|x)\s+$',left):continue
        if re.search(r'(?:[+−$£€%#:/\-–—]|\d[.,]?)\s*$',left):continue
        if not (broader and u=='order') and re.search(r"(?i)\b(?:pin|serial|account|reference|number|version|phone|room|invoice|order|item|code|address|zip|fax|id|ref|isbn|route|page|tracking|password|ticket|extension|apartment|suite|model|flight|chapter|unit|article|section)\s*(?:is|was|no[.]?)?\s*$",left):continue
        if re.search(r'(?i)\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*$',left):continue
        if v in ('am','pm','percent','per','th','nd','rd','st','hundredth','point','times'):continue
        if 1800<=num<=2199:continue
        yield (m.start(),m.end(),num,token,L,R)
class Gate(nn.Module):
    """Dependency-only readout. No context word identities, answer slots or external profiles."""
    def __init__(self):
        super().__init__()
        self.ff=nn.Sequential(nn.Linear(10,12),nn.Tanh(),nn.Linear(12,1))
    def forward(self,f):
        return self.ff(f).squeeze(-1)
def measurements(arc,relation,pos,index):
    """Local posteriors for the last numeral token, including likely head POS."""
    a=arc.softmax(-1)
    r=relation.softmax(-1)
    p=pos.softmax(-1)
    out=[]
    for j,u in index:
        w=a[j,u,1:]
        pp=w@p[j]
        out.append(torch.stack([r[j,u,12],r[j,u,1],r[j,u,3],p[j,u,10],p[j,u,5],
                                pp[1],pp[2],pp[6],w[u+1:].sum(),w.max()]))
    if out:return torch.stack(out)
    return torch.zeros(0,10)
def permitted(x):
    for c in spans(x,True):
        end=c[1]
        if re.match(r"(?i)\s+(?:to|through|by|x|or)\s+(?:\d+|[a-z-]+\b)",x[end:]):
            t=split(x[end:])
            if len(t)>1 and (t[1].isdigit()or norm(t[1])in VALUE):continue
        yield c
def identifier_guard(normalized,pending,meta):
    # The ambiguous word "order" must have been read as a verb by the model.
    words=split(normalized);ids=meta['ids']
    for u in pending:
        if u>1 and norm(words[u-2])=='order':
            if u-1 not in ids or meta['pos'][ids.index(u-1)]!=6:return False
    return True
def normalize(x,cs,probs):
    # A single fixed form represents a potential quantity to the syntax model.
    # The magnitude is absent from its input. Positions exist only inside E.
    text='';end=0;data={}
    for c,p in zip(cs,probs,strict=True):
        first,last,n,w,_,_=c
        if p<.60:continue
        text+=x[end:first];data[len(split(text))+1]=n
        text+='2';end=last
    return text+x[end:],data
def pack(meta,vec,pending,scope=False):
    """The only lexical payloads are two fuzzy vectors or a bounded scalar."""
    ids=meta['ids'];h=meta['heads'];r=meta['types'];p=meta['pos']
    assert len(ids)==len(vec)
    accepted={}
    for u,n in pending.items():
        j=ids.index(u);i=h[j]-1
        if i<0 or p[i]!=1 or p[j]!=10 or r[j]!=12:continue
        children=[i0 for i0,head in enumerate(h)if head==j+1]
        if children and not (scope and all(r[ix]==10 and p[ix]==4 and ix+1 not in h for ix in children)):continue
        assert not any(struct.unpack('<64f',vec[j])) and type(n)==int and 0<=n<10000
        accepted[j]=n
    # Fall back to original unmodified parse if ANY contracted constituent is invalid.
    if len(accepted)!=len(pending):return None,{}
    values=[(1,accepted[j])if j in accepted else (0,v)for j,v in enumerate(vec)]
    return (tree(h,r,p,values,meta['question'])if ids else (meta['question'],None)),accepted
def visit(g):
    if g:
        yield g
        for c in g[3]:yield from visit(c)
def change(node,src,dst):
    assert type(dst)==int and 0<=dst<10000
    r,p,value,cs=node
    if value==(1,src):value=(1,dst)
    return (r,p,value,tuple(sorted(change(c,src,dst)for c in cs)))
def lexical_table(packets,proj):
    import numpy as np
    from role_ed_v601 import rep
    keys=sorted({v for q,g in packets for _,_,(k,v),_ in visit(g) if k==0})
    rt={}
    for i in range(0,len(keys),256):
        part=keys[i:i+256]
        assert all(type(v)is bytes and len(v)==256 for v in part)
        h=torch.from_numpy(np.frombuffer(b''.join(part),dtype=np.float32).copy().reshape(-1,64))
        val,k=(rep(h)@proj.weight.T).topk(2,1)
        assert torch.isfinite(val).all()
        for a,b,r,word in zip(val[:,0].tolist(),val[:,1].tolist(),k[:,0].tolist(),part):
            rt[word]=proj.words[r] if a>.975 and a-b>1e-5 else '?'
    return rt
def decode(packet,g,table,spell_out=False):
    from paired_ed_v715 import better
    def rec(node):
        if not node:return
        r,p,(k,v),cs=node
        if k==0:word=table[v]
        else:
            assert k==1 and type(v)is int and 0<=v<10000 and r==12 and p==10 and all(a==10 and b==4 and not d for a,b,c,d in cs)
            word=english(v)if spell_out else str(v)
        return (r,p,word,tuple(sorted(rec(c)for c in cs)))
    q,z=packet;node=rec(z)
    # Sort using canonical numeric spelling only. Surface notation is picked at the end.
    if spell_out:
        a=decode(packet,g,table)
        return [english(int(w))if w.isascii() and w.isdigit() else w for w in a['tokens']]
    return dict(q=q,graph=node,tokens=better(g,q,node))

def grouped_input(s,candidates):
    # Use ONE canonical role probe for all explicit numeric quantities.
    # Keep single English words intact so that pronoun "one" retains its syntax.
    text='';end=0;out=[]
    for start,stop,value,w,L,R in candidates:
        text+=s[end:start];out.append(len(split(text)))
        text+='2' if w[0].isdigit() or len(split(w))>1 else w
        end=stop
    return text+s[end:],out
