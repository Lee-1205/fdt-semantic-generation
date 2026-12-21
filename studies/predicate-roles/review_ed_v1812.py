"""Audit saved predictions and predicate choices. Never run an encoder/decoder."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, os, shutil, time
from memory_ed_v1799 import Watch
w = Watch()
w.check(True)
start = time.monotonic()
A = Path('research/artifacts')
E = Path('../outputs/FDT_PREDICATE_ROLES_20261221_evidence/selection')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

def guard():
    w.check()
    assert __debug__ and time.monotonic() - start < 45
    assert shutil.disk_usage('.').free > 82 * 2**30 + 513 * 2**20

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(262144), b''):
            guard()
            h.update(chunk)
    return h.hexdigest()

def jfile(f):
    guard()
    return json.loads(Path(f).read_bytes())

def path(v, name):
    return A / ('ed_v%d_dec17' % v) / name

def data(v, name):
    guard()
    with np.load(path(v, name+'.npz'), allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

assert digest(E/'paired.json') == '363e035cde5eb5fab2b8e63de75c621f51362f6c92be8f893056de2982614b0d'
audit = jfile(E/'paired.json')
groups = jfile(E/'combinations.json')
for key, expected in audit['input_sha'].items():
    assert digest(key) == expected, key
labels = jfile(path(1787,'labels.json'))
gen = jfile(path(1796,'generated.json'))
vocab = jfile(path(1096,'roots.json'))
with np.load(path(1790,'prior.npz'), allow_pickle=False) as z:
    good = z['good']
assert len(labels) == 192 and len(np.unique(good)) == len(good)
geo = data(1794,'geometry0')
sindex = geo['pos']
assert (sindex >= 0).all() and (sindex < len(geo['sense'])).all()
assert np.array_equal(geo['row'][sindex],geo['owner'])
allowed = defaultdict(list)
for idx, sid, token in zip(geo['owner'],geo['sense'][sindex],geo['words']):
    assert 0 <= idx < len(good) and 0 <= token < len(vocab)
    allowed[int(good[idx])].append((int(sid),vocab[token]))
source = data(1794,'words0')['full']
counts = {}
for mode, expected in audit['cross'].items():
    guard()
    variant, method = mode.split('_')
    dec = data(1794,'decisions'+variant[-1])[method]
    assert len(dec) == 512
    out = gen[mode]
    grouped = defaultdict(list)
    paired = defaultdict(list)
    total = [0]*4
    for j,q in enumerate(labels):
        k = 320+j
        s = int(dec[k])
        root, text = out['base'][k],out['sent'][k]
        cs = int(s in q['meanings'])
        cw = int(bool(text) and root in q['accept'])
        total[2*cs+cw] += 1
        flags = (cs,cw,cs*cw)
        key = q['base']+' '+q['object']
        grouped[key].append(flags)
        if j%2:
            u=labels[j-1]
            assert u['pair']==q['pair'] and u['base']==q['base'] and u['object']!=q['object']
            assert u['voice']==q['voice'] and u['negative']==q['negative']
            paired[u['base']+' '+u['object']+'/'+q['object']].append(tuple(t*r for t,r in zip(flags,last)))
        last=flags
        if mode!='mode0_full':
            continue
        l = allowed[k]
        possible = [r for h,r in l if h==s]
        truth = [r for h,r in l if h in q['meanings']]
        rec = audit['per_row'][j]
        assert q['original']==rec['input'] and q['meanings']==rec['truth'] and q['accept']==rec['label']
        assert (j,s,root,text,cs,cw)==tuple(rec[u] for u in ['j','prediction','selected','output','sense','word'])
        assert (k in good)==bool(l)==rec['observed']
        assert (source[k] >= 0)==bool(l)
        if l:
            assert vocab[source[k]]==root and root in [r for h,r in l]
        assert rec['all']==possible and rec['choices']==truth
        assert rec['compatible']==(root in possible) and rec['supported']==bool(possible)
        assert rec['possible']==bool(set(q['accept']).intersection(possible))
        assert rec['strict']==bool(set(q['accept']).intersection(truth))
    assert total==expected['cross']
    for level,d,n in [('roots',grouped,48),('paired',paired,24)]:
        assert len(d)==n and all(len(c)==4 for c in d.values())
        assert {k:list(map(sum,zip(*v))) for k,v in d.items()}==groups[mode][level]
    counts[mode]=total
a = data(1807,'before')['valid'].astype(bool)
b = data(1807,'packet')['valid'].astype(bool)
inspect = data(1807,'inspect')
assert len(a)==len(b)==120 and int(a.sum())==100 and int(b.sum())==106 and not (a & ~b).any()
assert np.all(inspect['sites'][~b]==-1) and not inspect['masks'][~b].any()
cases=[(q['row'],q['prior'],q['after'],q['sites']) for q in audit['cases_120_changed_or_unavailable']]
assert cases==[(int(i),int(a[i]),int(b[i]),int(inspect['sites'][i,0])) for i in np.nonzero(~a | ~b)[0]]
guard()
print(json.dumps(dict(cross=counts,groups=48,contrasts=24,packet=[int(a.sum()),int(b.sum())],
    evidence=digest(E/'paired.json'),pairs=digest(E/'combinations.json'),script=digest(__file__),
    seconds=time.monotonic()-start,model_calls=0,updates=0)))
