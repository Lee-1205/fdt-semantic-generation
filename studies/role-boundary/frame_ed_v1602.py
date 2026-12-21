"""Finite English event frames. Inputs are inferred dependencies, morphology and function markers.
No ids for content words, sentence matches or reference alternatives.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Frame:
    actor: int
    predicate: int
    patient: int
    determiner: int
    number: int
    modifier: int
    time: int
    passive: bool
    negative: bool
    plural: bool

    def content(self):
        return tuple(k for k in (self.actor, self.predicate, self.determiner,
                                  self.number, self.modifier, self.patient, self.time) if k >= 0)

def analyze(tags, roles, funcs):
    """One uncoordinated past event. Indices relative to this sentence only."""
    n=len(tags)
    if n!=len(roles) or n!=len(funcs) or n<3:
        return None
    if any(t in ('CC','MD','WDT','WP','WRB') for t in tags):
        return None
    when=n-1 if funcs[-1]=='time' else -1
    last=n-int(when>=0)
    if last<3 or any(f=='time' for f in funcs[:last]):
        return None
    if any(r in ('ccomp','advcl','conj','parataxis','xcomp') for r in roles):
        return None
    passive=funcs[last-2]=='by'
    if passive:
        actor=last-1
        verb=last-3
        if verb<2:
            return None
        neg=funcs[verb-1]=='not'
        aux=verb-1-int(neg)
        if aux<1 or funcs[aux] not in ('be','was','were') or tags[aux]!='VBD':
            return None
        if tags[verb] not in ('VBN','VBD') or roles[verb]!='root':
            return None
        lo,hi=0,aux
        if roles[actor] not in ('obl:agent','obl','nmod','obj'):
            return None
        if roles[hi-1] not in ('nsubj:pass','nsubj'):
            return None
        reserved={aux,last-2}
    else:
        actor=0
        neg=funcs[1]=='do'
        verb=1+2*int(neg)
        if verb>=last-1 or roles[verb]!='root' or roles[actor]!='nsubj':
            return None
        if neg and (funcs[2]!='not' or tags[1]!='VBD' or tags[verb] not in ('VB','VBP')):
            return None
        if not neg and tags[verb]!='VBD':
            return None
        lo,hi=verb+1,last
        if roles[hi-1]!='obj':
            return None
        reserved={1} if neg else set()
    if neg:
        reserved.add(verb-1)
    det=qty=adj=-1
    patient=hi-1
    if patient<lo:
        return None
    if funcs[lo]=='article':
        det=lo
        reserved.add(lo)
        lo+=1
    if lo<patient and tags[lo]=='CD':
        qty=lo
        lo+=1
    if lo<patient and (roles[lo] in ('amod','compound','nmod:poss') or tags[lo] in ('JJ','JJR','JJS','NN','VBN','VBG')):
        adj=lo
        lo+=1
    if lo!=patient or any(funcs[j] for j in range(last) if j not in reserved):
        return None
    if tags[patient] not in ('NN','NNS','NNP','NNPS','PRP') or tags[actor] not in ('NN','NNS','NNP','NNPS','PRP'):
        return None
    plural=tags[patient] in ('NNS','NNPS')
    if qty>=0 and not plural:
        return None
    if passive and ((funcs[aux]=='was' and plural) or (funcs[aux]=='were' and not plural)):
        return None
    return Frame(actor,verb,patient,det,qty,adj,when,passive,neg,plural)
