"""Loss and intervention operators. Neither changes the input or the deployed architecture."""
def compete(arc,rel,mask,labels):
    # A discriminator across candidate children of one governor. The label logits
    # were read once at each child's own top-1 head; this is a ranking surrogate.
    import torch
    from torch.nn import functional as F
    head,role=labels[:,:mask.size(1),:2].unbind(2)
    lp=arc.log_softmax(-1)
    subj=rel.log_softmax(-1)[:,:,1:3].logsumexp(-1)
    valid=mask & (head>0) & ((role==1)|(role==2))
    entries=valid.nonzero()
    if not len(entries):return arc.sum()*0
    i,j=entries.unbind(1);h=head[i,j]
    key=i*lp.size(2)+h
    single=key.bincount()[key]==1
    i,j,h=i[single],j[single],h[single]
    if not len(i):return arc.sum()*0
    s=lp.transpose(1,2)[i,h]+subj[i]
    s=s.masked_fill(~mask[i],-1.e4)
    return F.cross_entropy(s,j)
def exchange(packet):
    # Operate only on predicted anonymous nodes, swap values, keep all incident relations.
    question,root=packet
    if not root:return
    def one(n,role):
        a=[c for c in n[3] if c[0]==role]
        return a[0] if len(a)==1 else None
    inner=one(root,29)
    if not inner:return
    a,b=one(root,1),one(inner,1)
    if not a or not b or a[2]==b[2]:return
    def walk(n):
        val=b[2] if n is a else a[2] if n is b else n[2]
        return n[0],n[1],val,tuple(sorted(walk(c)for c in n[3]))
    return question,walk(root)
