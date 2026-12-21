"""Word-excluded least-squares gate for lexical and contextual evidence.
Scores are centered on training means. No dictionary or text input at run time.
"""
import numpy as np

def parts(x,model):
    b=model['bj'];n=model['mj']
    # Separate additive prior from the form and cross-channel terms.
    static=(x[:,9:201]-n[9:201])@b[9:201]
    rest=(x[:,:9]-n[:9])@b[:9]+(x[:,201:393]-n[201:393])@b[201:393]
    ctx=(x[:,201:297]-model['mc'])@model['bc']
    return np.column_stack((static,rest,ctx))

def gate_inputs(values):
    p,r,c=values.T
    a,b,d=abs(p),abs(r),abs(c)
    clash=(p*c<0).astype('d')
    return np.column_stack([np.ones(len(p)),a,b,d,clash,clash*a,clash*d,
              a*d,p*c,p*r,c*r,np.minimum(b,d),abs(c-r),abs(r+c)])

def dispatch(vals,coef):
    p,r,c=vals.T
    h=np.clip(gate_inputs(vals)@coef,0,1)
    return np.column_stack([p+r,.5*p+r,r,c,h*p+r,h])

def fit_gate(u,truth,w,tick):
    # Fit a continuous strength, regularized toward the fixed half baseline.
    static,rest,context=u.T
    Z=gate_inputs(u)*static[:,None]
    prior=np.zeros(Z.shape[1]);prior[0]=.5
    tick(1,1)
    return np.linalg.solve((Z.T*w)@Z+8*np.eye(Z.shape[1]),Z.T@(w*(truth-rest))+8*prior)
