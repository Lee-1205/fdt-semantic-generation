"""Case agreement in English and productive plural fallback for ambiguous or missing forms."""
from standalone_read_ed_v1562 import Output as Base
from collections import defaultdict
import numpy as np

class Output(Base):
    def __init__(self,read,load):
        super().__init__(read,load)
        self.count=dict(zip(read(900,'keys')['vocab'],load(1551,'profiles')['count']))
        self.irreg=defaultdict(set)
        for k,bases in read(1094,'grammar')['irregular'].items():
            f,t=k.split('|')
            if t=='n'and len(bases)==1:self.irreg[bases[0]].add(f)
    def form(self,base,tag):
        best=super().form(base,tag)
        if not base or tag!='NNS':return best
        count=self.count
        candidates={s for _,s in self.rules[base,tag]}|self.irreg[base]
        if best:candidates.add(best)
        if base.endswith('s') and count.get(base,0)>=4:candidates.add(base)
        support=sorted([(int(count.get(w,0)),w) for w in candidates],reverse=True)
        if support and support[0][0]>=4*(1+sum(f for f,_ in support[1:])):return support[0][1]
        return best
    def readout(self,packet,tick):
        t=super().readout(packet,tick)
        nominative=dict(me='i',him='he',her='she',us='we',them='they')
        accusative={v:k for k,v in nominative.items()}
        for row,(incoming,order,negative,plural) in zip(t,packet['style']):
            for j in [3,4]:
                case=nominative if j==3+incoming and order<2 else accusative
                row[j]=case.get(row[j],row[j])
        return t
