"""Prefer complete nominal spans and licensed bare forms after likely modals.
Statistics come only from training. Do not canonicalize uppercase proper nouns."""
def reconcile(lines,o,t,g,guard):
    out=t.copy()
    labels=g['tags']
    counts=[0,0]
    for i,line in enumerate(lines):
        if i%100==0:guard()
        at=o[i]
        q=[labels[j]for j in t[at:o[i+1]]]
        for k in range(1,len(line)-1):
            w=line[k]
            if not w.isalpha()or not w.islower():continue
            # Avoid converting a comparative when a nominal complement still follows.
            if q[k-1]=='DT' and q[k]in ('JJ','JJR','JJS','NNP','VBN','VBG','RB') and q[k+1]in ('.',',','WP','WDT'):
                if g['known'].get(w)==['n'] and w not in g['seen']:
                    out[at+k]=labels.index('NN');counts[0]+=1
            if q[k]=='MD' or q[k-1] not in ('NNP','NN','NNPS','PRP','NNS'):continue
            freq=g['seen'].get(w,[])
            if not freq or freq[labels.index('MD')]<max(5,0.75*sum(freq)):continue
            j=k+1
            while j<len(line)and q[j]=='RB':j+=1
            if j+1>=len(line) or q[j+1] not in ('DT','CD','PRP$','PRP'):continue
            u=line[j]
            if not (u.isalpha() and u.islower() and 'v' in g['known'].get(u,[]) and g['forms'].get(u+'|VB',u)==u):continue
            out[at+k]=labels.index('MD')
            out[at+j]=labels.index('VB')
            counts[1]+=1
    return out,counts
