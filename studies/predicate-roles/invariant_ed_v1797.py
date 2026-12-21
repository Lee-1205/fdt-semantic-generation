"""Infer unchanged past and ablaut participle using earlier corpus evidence.
No list of test verbs. Guard against attested competing past forms."""
from margin_ed_v1744 import Output as Base

def same_form(g):
    distinct={v for key,v in g['forms'].items() if key.endswith('|VBD') and key.split('|')[0]!=v}
    def tested(w,h):
        return (w not in distinct and 'v' in g['known'].get(w,[]) and
            h[g['tags'].index('VBN')]>=2 and h[g['tags'].index('VB')]>=1
            and g['forms'].get(w+'|VBN')==w and g['forms'].get(w+'|VB')==w)
    return {w for w,h in g['seen'].items()if tested(w,h)}

class Output(Base):
    def __init__(self,read,load):
        super().__init__(read,load)
        self.fixed=same_form(read(1094,'grammar'))
    def form(self,base,tag):
        v=super().form(base,tag)
        if not base or tag not in ('VBD','VBN') or self.rules[base,tag]:return v
        if tag=='VBD' and base in self.fixed:return base
        if tag!='VBN' or v or base.count('i')!=1:return v
        past=base.replace('i','a');part=base.replace('i','u')
        if (set(self.exceptions[base])=={past,part} and
            {w for _,w in self.rules[base,'VBD']}=={past}):return part
        return v
