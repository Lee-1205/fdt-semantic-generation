"""V623 exploratory graph intervention. Two competing complements, shared predicate evidence.
Only a predicted lexical tree and training counts enter this module.
"""
from collections import Counter
from graph_ed_v604 import TYPES
from mood_ed_v620 import label, walk, clause_words
from frames_ed_v622 import local, adjust_late
from quantified_ed_v618 import cast
from order_ed_v605 import normalize

def bind(g, table, frames, *, definite, transfer):
    if not g or g[1]!=6 or g[2] not in table:
        return g, ''
    if any(label(c) in ('aux:pass','nsubj:pass','ccomp') and c[1] not in (1,2) for c in g[3]):
        return g,''
    options=[]
    for person in g[3]:
        if person[1] not in (1,2,5) or label(person) not in ('nsubj','obj','iobj','obl:unmarked','ccomp'):
            continue
        if any(label(y)=='case' for y in person[3]): continue
        if len([k for k in g[3] if label(k)=='nsubj' and k is not person])!=1: continue
        for action in person[3]:
            if action[1]!=6 or label(action) not in ('acl','acl:relcl','advcl','ccomp'): continue
            a=action[3]
            marks=[c for c in a if c[2]=='that' and not c[3] and label(c) in ('mark','nsubj','obj')]
            actors=[c for c in a if label(c)=='nsubj' and c[2] not in ('that','?')]
            objs=[c for c in a if label(c)=='obj' and c[2] not in ('that','?')]
            if len(marks)!=1 or len(objs)!=1 or len(actors)!=1: continue
            if not any(label(c) in ('obl','obl:unmarked','advmod') and c[2]!='?' for c in a): continue
            obj=objs[0]
            num=any(label(c)=='nummod' and c[2]!='?' for c in obj[3])
            det=any(label(c)=='det' and c[2]!='?' for c in obj[3])
            if not (num or definite and det): continue
            options.append((person,action,marks[0],obj))
    if len(options)!=1: return g,''
    person,action,mark,obj=options[0]
    left=[k for k in g[3] if k is not person]
    if any(label(k) in ('obj','iobj') for k in left): return g,''
    person_kids=[c for c in person[3] if c is not action]
    sub=cast(action,'ccomp',[cast(k,'mark') if k is mark else k for k in action[3]])
    content=cast(g,label(g),left+[cast(person,'iobj',person_kids),sub])
    stop=frames.gate(content)
    if not stop: return content,'content'
    if not transfer: return g,'hold'
    # The relative pronoun fills the lower object slot. The noun phrase goes to
    # the reporting verb. Keep adjuncts at their predicted parents.
    rel=cast(action,'acl:relcl',[cast(k,'obj') if k is mark else k for k in action[3] if k is not obj])
    listener=cast(person,'iobj',person_kids+[rel])
    return cast(g,label(g),left+[listener,obj]),'relative'

def realize(g,q,grammar,table,frames,**config):
    n,action=bind(normalize(g) if g else None,table,frames,**config)
    if n and n[2] in table and any(label(k)=='ccomp' for k in n[3]):
        n=local(n)
        words=adjust_late(clause_words(n,q,grammar),n)
    else:
        words=clause_words(n,q,grammar)
    assert Counter(words)==Counter(v[2] for v in walk(g))
    return dict(graph=n,question=q,words=words,phrase=' '.join(words).replace(" n't","n't").replace(" '","'"),edit=action)

def assess_gap(g,listener,agent,speaker,verb,noun,count):
    """Offline. Evaluate the intended reading only, with explicit role binding."""
    def child(n,w,labels):
        return next((c for c in (n[3] if n else ()) if c[2]==w and label(c) in labels.split()),None)
    rec=child(g,listener,'iobj')
    rel=child(rec,verb,'acl:relcl acl')
    top=child(g,noun,'obj')
    act=next(k for k in walk(g) if k[2]==verb)
    f=dict(recipient=bool(rec),reported_object=bool(top),quantity=bool(child(top,count,'nummod')),
           matrix=g[2]=='told' and bool(child(g,speaker.lower(),'nsubj')),
           actor=bool(child(rel,agent.lower(),'nsubj')),relative_object=bool(child(rel,'that','obj')),
           misplaced=bool(child(act,noun,'obj')))
    return dict(**f,complete=not f['misplaced'] and all(v for k,v in f.items() if k!='misplaced'))