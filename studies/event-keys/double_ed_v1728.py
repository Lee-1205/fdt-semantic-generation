"""Use a shared doubled stem for past and participle. Keep attested forms first."""
from analogy_ed_v1635 import Output as Old
class Output(Old):
    def form(self,base,tag):
        v=super().form(base,tag)
        if v or not base or tag not in ('VBD','VBN') or self.rules[base,tag]:return v
        forms=set(self.exceptions[base])
        if len(forms)!=2:return None
        stem=base+base[-1]
        if forms=={stem+'ed',stem+'ing'}:return stem+'ed'
        return None
