"""A restricted finite-predicate reading after AUX NEG or between strongly tagged names."""
from modifier_ed_v1690 import joint
def repair(tags,rel,fn,avail,op,nominal,strong,allow,verb):
    off=len(tags)-int(bool(fn) and fn[-1]=='time')
    fail=(None,{},0)
    if off<3 or fn[0] or not avail[0,0] or not strong[0,0]:return fail
    t=list(tags);r=list(rel)
    # A verb under overt do-support must use its bare form.
    if off>=7 and fn[1:5]==['do','not','','article'] and op[5,5] and t[1:3]==['VBD','RB']:
        if not avail[3,0] or not verb[3,0] or rel[3]!='root' or rel[0]!='nsubj':return fail
        t[3]='VB';site=3;form=0
    elif (off==3 and not any(fn[:3]) and t[1]=='VBN' and strong[2,0]
            and avail[2,0] and avail[1,1] and verb[1,1] and rel[0] in ('nsubj','nsubj:pass')):
        t[1]='VBD';r[:3]=['nsubj','root','obj'];site=1;form=1
    else:return fail
    new,c,d=joint(t,r,fn,avail,op,nominal,strong,True,True,allow)
    if new is None or new.predicate!=site:return fail
    c[site]=form
    return new,c,d+1
