"""Public aggregate audit, no network or external libraries. Run with assertions on."""
import json
from pathlib import Path

def verify():
    data=json.loads(Path(__file__).with_name("quantity.json").read_bytes())
    runs=data["runs"]
    assert [r["updates"] for r in runs.values()]==[328,328,328,0,0,0]
    assert len({runs[str(v)]["weights"] for v in range(721,725)})==1
    for v in (719,720,721):
        r=runs[str(v)]
        assert r["exposure"]==2567*8 and len(set(r["states"]))==5
    assert sum(r["calls"]for r in runs.values())==2816
    s=data["natural"]
    a=runs["722"]["scores"]["gate"]
    assert s["n"]==a["positive"]==189 and s["accepted"]==a["right"]==151
    assert s["readable"]==a["right_and_head_read"]==137
    assert s["original_raw"]-s["pre_and_text"]==32
    assert s["readable"]-s["pre_and_text"]==6
    t=data["aligned"]
    assert sum(t.values())==256
    assert t["11"]+t["10"]==runs["721"]["scores"]["gate"]["binding"]==199
    assert t["11"]+t["01"]==a["binding"]==222
    for k in ("old","new"):
        b=[r for r in data["scope_histogram"]if r[0]==k]
        total=sum(r[-1] for r in b)
        assert total=={"old":72,"new":30}[k]
        for variant,start in (("leaf",1),("gate",4)):
            result=runs["724"]["scores"][variant]
            counts=[sum(r[c]*r[-1]for r in b)for c in range(start,start+3)]
            if k=="new":
                assert counts==[result[c] for c in ("mod_bound","mod_scope","mod_text")]
                assert sum(r[-1]*all(r[start:start+3])for r in b)==result["mod_all"]
                assert counts==[sum(r[c] for r in data["scope_cases"]) for c in range(start,start+3)]
            else:
                assert (counts[0],counts[2])==(result["bound"],result["exact"])
            print(k,variant,total,counts)
    scores=runs["724"]["scores"]["gate"]
    assert scores["edits"]==scores["edit_tokens"]==scores["edit_bound"]==109
    assert scores["mod_edit"]==scores["mod_scope"]==21
    print("Verified aggregate counts. The input texts and model weights remain local.")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify()
