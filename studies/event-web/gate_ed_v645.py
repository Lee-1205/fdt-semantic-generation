"""V645. Graph-only experimental local gate for auxiliary and adverb order."""
from graph_ed_v604 import TYPES
from context_order_v638 import ContextOrder
class Guarded(ContextOrder):
    def realize(self,packet,adjust=True):
        # keep prior licensed adverb templates on the main predicate
        q,g=packet
        mode=self.mode
        if g and g[1]==6 and not q:
            labels=[TYPES[c[0]] for c in g[3] if not c[3]]
            if 'aux' in labels and 'advmod' in labels:self.mode='off'
        try:return super().realize(packet,adjust)
        finally:self.mode=mode
