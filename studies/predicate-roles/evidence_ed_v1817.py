"""Resolve attested paradigm families on both sides of an event packet.
No sentence labels, example retrieval, or spelling preservation channel."""
from invariant_ed_v1797 import Output as Prior
from finite_ed_v1810 import recover as finite
from modifier_ed_v1690 import joint

def recover(tags, rel, fn, avail, op, nominal, strong, allow, attested, invariant):
    old = finite(tags, rel, fn, avail, op, nominal, strong, allow, attested, invariant)
    if old[0] is not None:
        return old
    n = len(tags) - int(bool(fn) and fn[-1]=='time')
    if n not in (6,7) or fn[:5] != ['', 'do', 'not', '', 'article']:
        return old
    if tags[0] not in ('NNP','NN','PRP') or not nominal[0] or not avail[0,0]:
        return old
    if tags[1:3] != ['VBD','RB'] or tags[3] not in ('VBG','VBN','VBD','NN') or tags[4]!='DT':
        return old
    if rel[:2]!=['nsubj','aux'] or rel[3]!='root' or rel[4]!='det' or rel.count('root')!=1:
        return old
    if not (attested[3] or (strong[0,0] and strong[3,1]) or invariant[3]):
        return old
    if not avail[3,0] or rel[n-1] not in ('obj','compound') or not nominal[n-1] and n==6:
        return old
    if n==7 and (not op[5,5] or not avail[n-1,2] or tags[n-1] not in ('NNS','NNPS')):
        return old
    if n==6 and (not avail[n-1,0] or tags[n-1] not in ('NN','NNP')):
        return old
    p = list(tags)
    r = list(rel)
    p[3], r[n-1]='VB','obj'
    f,c,d=joint(p,r,fn,avail,op,nominal,strong,True,True,allow)
    if f is None or not f.negative or f.passive or f.plural!=(n==7):
        return old
    if (f.actor,f.predicate,f.patient,f.determiner)!=(0,3,n-1,4):
        return old
    c[3]=0
    if n==7:c[n-1]=2
    return f,c,d+1,4

def unchanged_past(grammar):
    past={}
    for k,v in grammar['forms'].items():
        if k.endswith('|VBD'):
            past.setdefault(v,set()).add(k.split('|')[0])
    return {v for v,s in past.items() if s=={v} and 'v' in grammar['known'].get(v,[])}

class Output(Prior):
    def __init__(self,read,load):
        super().__init__(read,load)
        self.same=unchanged_past(read(1094,'grammar'))
    def form(self,base,tag):
        v=super().form(base,tag)
        if not base or tag not in ('VBD','VBN') or self.rules[base,tag]:
            return v
        forms=set(self.exceptions[base])
        if tag=='VBN' and not forms and base in self.same:
            return base
        if v or base.count('i')!=1:
            return v
        a=base.replace('i','a')
        u=base.replace('i','u')
        # A third variant may be a gerund or an extended participle.
        if not {a,u}<=forms or forms-{a,u,base+'ing',base+base[-1]+'ing',u+'en'}:
            return v
        if any(w!=expected for t,expected in [('VBD',a),('VBN',u)] for _,w in self.rules[base,t]):
            return v
        return a if tag=='VBD' else u
