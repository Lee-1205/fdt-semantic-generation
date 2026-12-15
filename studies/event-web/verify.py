"""Verify the published aggregate research evidence. Python 3.10+, standard library only."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT / name).read_bytes())

def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    m = read("metrics.json")
    paper = rows("event_counts.csv")
    assert len(paper) == 3968 and m["574"]["anchors"] == [497, 1020, 962]
    assert Counter(x["context"] for x in paper) == dict(same=1008, donor=2751, original=68, other=141)
    groups = defaultdict(list)
    for row in paper:
        if int(row["original_view"]):
            groups[row["event"]].append(row)
    assert len(groups) == 256 and all(len(g) == 5 for g in groups.values())
    complete = []
    for k, goal in zip(("ce", "balanced", "contrast"), ((3456,47,0,16,0),(3456,65,44,17,18),(2909,39,192,15,94)), strict=True):
        hits = [sum(int(x[k]) for x in paper if x["kind"] == t) for t in ("common","passive","insert")]
        good = {t:{key for key,g in groups.items() if all(int(x[k]) for x in g) and any(x["kind"]==t for x in g)} for t in ("passive","insert")}
        assert (*hits, len(good["passive"]), len(good["insert"])) == goal
        print(k, hits, f"{sum(hits)/len(paper):.2%}", "5/5", sum(map(len,good.values())))
        complete.append(good)
    assert [len(complete[1][t]&complete[2][t]) for t in ("passive","insert")] == [0,15]
    original = [sum(int(x[k]) for x in paper if int(x["original_view"])) for k in ("balanced","contrast")]
    assert original == [877,897]
    docs = rows("document_counts.csv")
    assert len(docs)==318
    totals = Counter()
    for row in docs:
        c = {k:int(v) for k,v in row.items() if k!="genre"}
        assert c["group"]-c["twenty"] == c["new"]-c["lost"]
        assert all(0<=v<=c["n"] for v in c.values())
        totals.update(c)
    assert totals == dict(n=1929,base6=1195,new6=1481,six=67,twenty=112,group=128,new=16,lost=0)
    assert all(m["603"]["classes"]["all"][k]==v for k,v in totals.items())
    assert [m[str(v)]["stats"]["full"]["novel"]["six"] for v in (598,599,600)]==[1195,1175,1481]
    assert sum(m["603"]["stages"].values())==1929
    assert m["602"]["errors"]==dict(role=448,absent_word=291,six_ok=1190)
    assert m["603"]["classes"]["real_long"]["group"]==0
    cap=read("coverage.json")
    assert (cap["all"]["n"],cap["all"]["twenty"],cap["long"]["n"],cap["long"]["extended"])==(1916,227,199,155)
    assert cap["all"]["words"]==22412 and cap["all"]["extended_words"]==21706
    print("web",dict(totals))
    for k,expected in read("sha256.json").items():
        assert hashlib.sha256((ROOT/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest()==expected,k
    print("Publication checks passed.")
if __name__=="__main__":
    check()
