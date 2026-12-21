import numpy as np
def balance(U,first,row,gold,wt,tick,steps=9):
    U=U.astype('d');w=np.zeros(U.shape[1])
    lam=10.;history=[]
    for j in range(steps):
        tick(1,1)
        val=U@w
        exp=np.exp(val-np.maximum.reduceat(val,first)[row])
        prob=exp/np.add.reduceat(exp,first)[row]
        loss=-np.log(prob[gold])@wt+.5*lam*w@w
        means=np.add.reduceat(U*prob[:,None],first,axis=0)
        H=(U.T*(prob*wt[row]))@U-(means.T*wt)@means+lam*np.eye(len(w))
        grad=(means-U[gold]).T@wt+lam*w
        w-=np.linalg.solve(H,grad)
        history.append(float(loss))
        assert np.isfinite(w).all()and np.max(np.abs(w))<100.
    assert np.max(np.diff(history))<.001
    return w,history
