"""Constrained event output with independent article, cardinal amount and time.
The V1580 English paradigm is shared by all frames. The encoder alone selects the slots.
"""
from regular_ed_v1580 import Output as Existing
import numpy as np

class Output(Existing):
    def render(self,packet,tick):
        base={k:v for k,v in packet.items()if k in ('scope','roles','valid','style','detail','names')}
        assert set(packet)==set(base)|{'required','number'}
        assert not np.any(base['roles'][:,:3]) and not base['style'][:,0].any()
        assert not np.any(base['roles'][:,4]) and np.isin(base['style'][:,1],[0,2]).all()
        assert packet['required'].shape==(len(base['valid']),2)
        # The standalone grammar has no reporter. The free lexical read position
        # is used only within D to avoid repeating the vocabulary projection.
        x=base['roles'].copy();x[:,0]=packet['number']
        words=self.readout(dict(base,roles=x),tick)
        out=[]
        for j,(row,style,ok)in enumerate(zip(words,base['style'],base['valid'])):
            if j%128==0:tick()
            qty,_,_,actor,_,verb,noun,det,date,adj,*_=row
            standalone,needs_det,needs_adj,*_=base['scope'][j]
            incoming,order,negative,plural=style
            if (not ok or None in row or not standalone or not all((actor,verb,noun))
                or bool(det)!=needs_det or bool(adj)!=needs_adj or
                (bool(qty),bool(date))!=tuple(packet['required'][j])):
                out.append(None);continue
            head=self.form(noun,'NNS') if plural else noun
            item=[s for s in (det,qty,adj)if s]+[head]
            if order==2:
                pred=['were' if plural else 'was']+(['not'] if negative else [])+[self.form(verb,'VBN')]
                event=item+pred+['by',actor]
            else:
                pred=['did','not',verb] if negative else [self.form(verb,'VBD')]
                event=[actor]+pred+item
            out.append(' '.join(event+([date] if date else [])) if all(event) else None)
        return out,words
