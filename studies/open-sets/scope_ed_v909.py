"""Sentence-local readings, with explicit treatment of incomplete tails. Use only input tokens."""
import torch
def partition(ids,terminators,limit=100):
    start=0
    for j,x in enumerate(ids):
        if int(x) in terminators or j+1-start==limit:
            yield ids[start:j+1]
            start=j+1
    if start<len(ids):yield ids[start:]

def read_spans(reader,segments,check=lambda:None,size=64):
    for j in range(0,len(segments),size):
        check()
        group=segments[j:j+size]
        v=torch.nn.utils.rnn.pad_sequence([torch.as_tensor(s,dtype=torch.long) for s in group],batch_first=True)
        assert 1<=v.shape[1]<=100
        p=reader.read(v,v>0)[1]
        assert torch.isfinite(p).all()
        yield torch.cat([q[:len(s)] for s,q in zip(group,p)])
