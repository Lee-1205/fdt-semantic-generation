"""A two-form irregular paradigm may inherit tags from a shorter, independently
attested stem. Both prefixed spellings must exist and exhaust the exception set."""
from english_ed_v1604 import Output as Prior
class Output(Prior):
    def analogy(self,base):
        forms=set(self.exceptions.get(base,[]))
        if len(forms)!=2:return {}
        options=set()
        for i in range(1,len(base)-2):
            prefix,stem=base[:i],base[i:]
            if not all(w.startswith(prefix) for w in forms):continue
            tags=[]
            for t in ('VBD','VBN'):
                evidence=[(n,prefix+w) for n,w in self.rules.get((stem,t),[]) if prefix+w in forms]
                if len(evidence)!=1:break
                tags.append(evidence[0][1])
            if set(tags)==forms:options.add(tuple(tags))
        if len(options)!=1:return {}
        return dict(zip(('VBD','VBN'),next(iter(options))))
    def form(self,base,tag):
        value=super().form(base,tag)
        if value or not base or tag not in ('VBD','VBN') or self.rules[base,tag]:return value
        return self.analogy(base).get(tag)
