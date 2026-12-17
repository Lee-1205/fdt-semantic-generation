"""Final surface selection. No sites, examples, prompt, score labels or indices of gold events."""
import numpy as np
def realize(r,vocab,mode='strict'):
    if mode not in ('strict','productive','conditional'):raise ValueError(mode)
    selected=vocab[r['choice']]
    if mode!='conditional':
        selected=np.where(r['use'],r['spell'],selected)
    accept=r['keep'] if mode=='strict' else r['ready']
    # Do not serialize guesses for a partial event.
    valid=accept.all(1)
    return [r.tolist() if ok else None for r,ok in zip(selected,valid,strict=True)]
