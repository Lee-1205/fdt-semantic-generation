"""Check the released aggregates. No model, local traces or network needed."""
from pathlib import Path
import json
from collections import Counter

def main():
    a=json.loads(Path(__file__).with_name("clause.json").read_bytes())
    assert a["order"]==a["prior_order"]
    assert a["updates"]*124==a["rows"]==48608
    assert len(a["shards"])==16 and a["checkpoints"]==[1,24,64,128,196,294,392]
    assert a["peak"]<6*2**30 and a["calls"]==10731
    for key,far,objs in [("off",1340,362),("fit",1345,355),("base",1347,364)]:
        d=a[key]["long"]
        assert (d["n"],d["far_las_n"],d["sub_obj_n"])==(519,2784,487)
        assert d["far_las"]==far and d["sub_obj"]==objs
    for key,b in a["lexical"].items():
        prev=a["fit" if "764" in key else "base"]
        c=b["change"]
        for field in ("joint","surface"):
            ix="joint" if field=="joint" else "n"
            assert b["metrics"]["all"][field]==prev["all"][field]+c["gain"][ix]-c["loss"][ix]
        if key.endswith("_morph"):
            t=c["total"]
            assert t["before"]-t["after"]==t["added"]==393 and t["excess"]==0
            assert b["metrics"]["long"]["no_word"]==369
    for j in range(2):
        stats=a["quantity"][str(j)]
        rows=[s for s in a["scope_rows"] if s["arm"]==j]
        assert len(rows)==36
        for key in ("n","both","value","edit","local","scope","text","all_ok"):
            assert sum(s[key]for s in rows)==stats[key]
        assert stats["both"]==(23,31)[j] and stats["text"]==(10,8)[j]
    for run in a["boundary"].values():
        assert run["sequence"]["full"]==2 and run["sequence"]["segments"]==48
        assert run["scope"]["edit_only"]==48
    print("PASS - aggregate checks only")

if __name__=="__main__":main()
