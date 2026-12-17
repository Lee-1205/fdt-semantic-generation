"""Frame cardinality is a structural assumption for isolated transfer events only.
No text features, conjunction rules, label lengths or label counts.
"""
import numpy as np
def partition(sc):
    labels=sc.argmax(1).numpy()
    heads=np.flatnonzero(labels==6)
    if len(heads)<2:return []
    # Favour a boundary where every slot has appeared once since the last cut.
    # The penalty is in log-score units. Break ties via learned boundary odds.
    probs=sc.numpy()
    c=np.cumsum(np.eye(8,dtype=np.int32)[labels,1:7],axis=0)
    history=np.zeros(6);out=[]
    for left,right in zip(heads,heads[1:]):
        b=probs[left:right]
        miss=np.abs(c[left:right]-history-1.).sum(axis=1)
        j=int(np.argmax(b[:,7]-b[:,:7].max(1)-8.*miss))+int(left)
        out.append(j);history=c[j]
    return out
