"""Corroborate ambiguous regular past forms using independent grammatical tags."""
from case_read_ed_v1563 import Output as Frozen
class Output(Frozen):
    def form(self,base,tag):
        old=super().form(base,tag)
        if old or not base or tag!='VBD' or self.exceptions[base]:return old
        if base.endswith('y') and base[-2:-1]not in 'aeiou':regular=base[:-1]+'ied'
        else:regular=base+('d'if base.endswith('e')else 'ed')
        rows=self.rules[base,tag]
        votes=sum(n for n,w in rows if w==regular)
        rest=sum(n for n,w in rows if w!=regular)
        support=sum(n for n,w in self.rules[base,'VBN'] if w==regular)
        if votes>rest and votes>=2 and support>=2 and votes+support>=4*rest:return regular
        return None
