"""V603. Grouped realization from predicted roles and TRAIN precedence only.
No raw DEV sentences, reference words, labels or offsets cross this interface.
"""
from collections import Counter

class PhraseOrder:
    # Slot IDs correspond to the attachment labels. Heads (1, 2, 7) own their dependents.
    owner = {8:7,9:7,10:7,12:1,13:1,14:1,15:1,16:2,17:2,18:2,19:2}

    def __init__(self, labels):
        self.count = Counter()
        self.patterns = {}
        for y, ask in labels:
            active = [i for i,t in enumerate(y) if t]
            heads = tuple(i for i in active if i not in self.owner)
            seq = tuple(sorted(heads, key=lambda j:y[j]))
            self.patterns.setdefault((heads,ask),Counter())[seq] += 1
            for i in active:
                for j in active:
                    if y[i] < y[j]:
                        self.count[ask,i,j] += 1
                        self.count[None,i,j] += 1

    def order(self, fields, ask):
        ids = [i for i,w in enumerate(fields) if w]
        heads = tuple(i for i in ids if i not in self.owner)
        assert all(self.owner.get(i,i) in ids for i in ids)
        def cost(i,j):
            a,b = self.count[ask,i,j],self.count[ask,j,i]
            c,d = self.count[None,i,j],self.count[None,j,i]
            return (a+4*(c+1)/(c+d+2))/(a+b+4)
        def ranking(group):
            return sorted(group,key=lambda i:sum(cost(j,i)for j in group))
        votes = self.patterns.get((heads,ask))
        core = votes.most_common(1)[0][0] if votes and sum(votes.values())>=5 else ranking(heads)
        order = [j for k in core for j in ranking([i for i in ids if self.owner.get(i,i)==k])]
        assert sorted(order)==ids
        return order

    def predict(self, fields, ask):
        order = self.order(fields, ask)
        text = " ".join(fields[i] for i in order).replace(" n't","n't").replace(" '","'")
        return {"order":order,"phrase":text,"question":ask}
