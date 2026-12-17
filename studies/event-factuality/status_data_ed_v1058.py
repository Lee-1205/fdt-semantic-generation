"""Offline authoring. Never imported by the model or by isolated inference."""
from events_ed_v1033 import *
OPS=[('',''),('try','tried'),('plan','planned'),('promise','promised'),('want','wanted'),('might','might'),('hope','hoped'),('decide','decided'),('intend','intended'),('attempt','attempted')]
FRESH=['bring','offer','pass','mail','read']
def predicate(action,op,neg):
    # neg=1 denies the upper act. neg=2 negates its complement.
    if not op:return ('did not '+ACTIONS[action][0])if neg else ACTIONS[action][1]
    lemma,preterite=OPS[op]
    verb=ACTIONS[action][0] if action<6 else FRESH[action-6]
    if op==5:return 'might '+('not 'if neg==2 else '')+verb
    upper='did not '+lemma if neg==1 else preterite
    return upper+(' not'if neg==2 else '')+' to '+verb
def event(f,op,neg,style,variant,extra=''):
    d,a,b,n,o,j,_=f
    vp=predicate(j,op,neg)
    y=f'On {d}, {a} {vp} {b} {n} {o}.'
    if op==0:
        assert j<6 and neg!=2
        frag=realize(f[:6]+[neg],style,variant)
    else:
        if extra:vp=extra+' '+vp
        frag={0:f'on {d}, {a} {vp} {b} {n} {o}',1:f'{a} {vp} {n} {o} to {b} on {d}',
              2:f'{a} {vp} {b} {n} {o} on {d}',5:f'on {d}, {a} {vp} {n} {o} to {b}',
              8:f'{a} on {d} {vp} {b} {n} {o}',10:f'{a}, on {d}, {vp} {n} {o} to {b}'}[style]
    w=words(frag.lower())
    roles=[w.index(q.lower()) for q in f[:5]]
    acts=ACTIONS[j] if j<6 else [FRESH[j-6]]
    roles.append(next(i for i,q in enumerate(w)if q in acts))
    return dict(text=frag,y=y,f=f[:6],roles=roles,aux=[op,neg,2 if op else neg,j],mode=style)
def document(rows,gaps):
    parts=[];labels=[];loc=[];cut=[]
    for i,r in enumerate(rows):
        s=r['text']
        if i==0 or gaps[i-1]=='. ':s=s[0].upper()+s[1:]
        if i:
            cut.append(len(labels));parts.append(gaps[i-1]);labels.extend([0]*len(words(gaps[i-1])));labels[cut[-1]]=7
        start=len(labels);labels.extend([0]*len(words(s)))
        ix=[j+start for j in r['roles']]
        for k,j in enumerate(ix):labels[j]=1+k
        loc.append(ix);parts.append(s)
    labels.append(0)
    x=''.join(parts)+'.'
    assert len(labels)==len(words(x))
    return dict(x=x,y=[r['y']for r in rows],frames=[r['f']for r in rows],aux=[r['aux']for r in rows],tag=labels,cut=cut,indices=loc)
def sample(r,f,op=None,neg=None,held=False,extra='',mode=None):
    if op is None:op=0 if r.random()<.28 else r.randrange(1,10)
    if neg is None:neg=r.choice([0,1]if not op else [0,2]if op==5 else [0,1,2])
    if mode is None:mode=r.choice([0,1,2,5] if op else list(range(6)))
    if op and held:f=f[:5]+[r.randrange(6,11),0]
    return event(f,op,neg,mode,r.randrange(8),extra)
def training():
    r=Random(1058)
    for _ in range(8192):
        rows=[]
        for f in facts(r,False,2):
            z=sample(r,f,extra=r.choice(['','', '','', 'really','actually']))
            rows.append(z)
        yield document(rows,[r.choice(LINKS)])
def panels():
    r=Random(758146)
    out={k:[]for k in ['positive','upper','inner','reversed','newverbs','newsyntax','adverbs','plain']}
    for i in range(256):
        fs=facts(r,True,2)
        ops=[r.choice([1,2,3,4,6,7,8,9])for _ in fs]
        modes=[r.choice([0,1,2,5])for _ in fs]
        link=r.choice(LINKS)
        for k,data in out.items():
            pair=[]
            for q,(f,op,mode) in enumerate(zip(fs,ops,modes)):
                if k=='reversed':f=[f[0],f[2],f[1],*f[3:]]
                if k=='plain':op=0
                if k=='newsyntax':mode=r.choice([8,10])
                if k=='upper':neg=1
                elif k=='inner':neg=2
                elif k in ('positive','reversed'):neg=0
                else:neg=None
                extra=r.choice(['quietly','later','finally','originally'])if k=='adverbs'else ''
                pair.append(sample(r,f,op,neg,k=='newverbs',extra,mode))
            data.append(document(pair,[link]))
    return out
