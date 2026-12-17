"""Use the same base score in each arm. Prediction has no access to reference labels."""
import numpy as np
from compare_ed_v1242 import matrix
from product_ed_v1232 import features
def predict(X,B,w,W,b,R,guard):
    guard()
    raw=features(X,B,'true',w)@W+b
    F=np.tanh(16*raw)
    D,G,fr,c,perm=[R[k]for k in ('D','G','fr','beta','perm')]
    prior=np.zeros_like(F)
    direct=np.zeros_like(F)
    indirect=np.zeros_like(F)
    for i,z in enumerate(matrix(X,D,G,fr)):
        guard()
        a=prior if i<2 else direct if i<4 else indirect
        a+=z*c[i]
    sem=direct+indirect
    return dict(base=raw,full=F+prior+sem,prior=F+prior,semantic=F+sem,lexical=F+direct,
        reverse=F+prior+sem[:,perm],linear=16*raw+prior+sem)
