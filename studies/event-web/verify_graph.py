"""Verify anonymized counts and two deterministic algorithms. Standard library only."""
from pathlib import Path
from collections import Counter
import hashlib,json
from graph_bounds import test as check_dp
from direction_ed_v613 import test as check_roles

P=Path(__file__).resolve().parent
def read(f):
    return json.loads((P/f).read_bytes())

def main():
    if not __debug__:raise RuntimeError("Use Python with assertions enabled.")
    for path,h in read("sha256.json").items():
        assert hashlib.sha256((P/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,path
    data=read("graph_counts.json")
    web=data["web"]["all"]
    assert len(data["doc_counts"])==data["documents"]==318
    assert sum(map(Counter,data["doc_counts"]),Counter())==Counter(web)
    assert [web[k] for k in ("n","v603","v604","phrase","v606","final","finalall")]==[1929,128,406,424,456,460,320]
    assert web["final"]-web["v603"]==web["fixed603"]-web["broke603"]==332
    assert sum(c.get("both",0) for c in data["edges"].values())==web["las"]==16687
    assert sum(c.get("total",0) for c in data["edges"].values())==web["arcs"]==21478
    parts=data["bounds"]["summary"]
    for a in parts.values():assert a["n"]==sum(x for k,x in a.items() if k!="n")
    assert sum((Counter(c) for k,c in parts.items() if k.startswith("split_")),Counter())==Counter(parts["all"])
    assert parts["all"]["order"]+parts["all"]["hit"]==811
    assert check_dp()==data["bounds"]["toy_cases"]==288 and check_roles()==data["direction"]["tests"]==144
    assert [r["updates"] for r in data["runs"]]==[1568,0,0,0,0,0]
    assert all(sum(r["calls"].values())==cost for r,cost in zip(data["runs"],[3790,317,163,233,135,156],strict=True))
    a=data["gate"]["all"]
    assert a["pre_extra"]-a["post_extra"]==a["rejected"]==24
    assert a["removed_correct"]==a["lost"]==a["gained"]==0
    assert a["pre_correct"]==a["post_correct"]==20216
    assert a["pre_hit"]==a["post_hit"]==web["final"]
    new=data["money"]
    assert data["earlier"]["web_old"]["values"]==15
    assert new["web_atomic"]["values"]==new["web_shared"]["values"]==16
    assert all(new[k+"_atomic"]["validated_direction"]==8 for k in ("test_from","test_up"))
    for test,first,pre,post,real in [(False,46,17,23,23),(True,49,22,20,28)]:
        names=[k[:-7] for k,v in new.items() if k.endswith("_atomic") and k!="web_atomic" and v["expected"] and k.startswith("test_")==test]
        totals=lambda arm:sum((Counter(new[k+"_"+arm]) for k in names),Counter())
        left=totals("shared")
        right=totals("atomic")
        assert left["expected"]==right["expected"]==right["values"]==64 and left["values"]==first
        assert (left["output"],right["output"])==(pre,post)
        assert sum(data["direction"]["stats"][k]["after"] for k in names)==real
    print("Web DEV: 128 -> 460 of 1929. With complete initial labeled links:",web["finalall"])
    print("Unordered subtree check: 288 cases. Directional phrase checks: 144.")
    print("Evidence hashes and aggregate counts agree.")
if __name__=="__main__":main()
