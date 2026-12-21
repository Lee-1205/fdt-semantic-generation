"""An open nominal decoder. No access to source tokens or test type inventories."""
from evidence_ed_v1817 import Output as Existing
from form_ed_v1831 import decode
import numpy as np

class Output(Existing):
    def __init__(self,read,load):
        super().__init__(read,load)
        self.morph=dict(load(1831,'decoder'))
    def readout(self,packet,tick):
        mask=packet['names']
        r=packet['roles'].copy()
        assert not mask[:,[0,1,2,4,5,7,8]].any()
        values=r[mask].copy();r[mask]=0
        w=super().readout(dict(packet,roles=r,names=np.zeros_like(mask)),tick)
        if len(values):
            tick()
            w[:,:9][mask]=decode(values,self.morph)
        return w
