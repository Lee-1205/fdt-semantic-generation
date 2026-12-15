"""Public arithmetic checks and a controlled graph intervention. Python 3.10+."""
from pathlib import Path
import hashlib
import json
from graph_ed_v604 import TYPES
from focus_ed_v642 import classify, apply
from predicate_ed_v644 import target

D = Path(__file__).resolve().parent

def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    hashes = json.loads((D / "sha256.json").read_bytes())
    for name, sha in hashes.items():
        data = (D / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == sha, name
    a = json.loads((D / "joint.json").read_bytes())
    for v, updates, exposure, calls in [(627,1568,100352,3933),(629,196,13328,1228),
               (631,196,13328,1216),(634,0,0,135),(636,0,0,135),(641,0,0,133),(642,0,0,133)]:
        run = a[str(v)]["run"]
        assert (run["updates"],run["exposure"],sum(run["calls"].values())) == (updates,exposure,calls)
        assert len(run["plan_SHA"]) == 64
        if updates:
            assert len(run["state_sha256"]) == 64
    for v, expected in [("627",488),("629",493),("631",494)]:
        s = a[v]["stats"]
        old, new, diff = (s["all/"+k] for k in ("old","new","change"))
        assert old["joint"] == 466 and new["joint"] == expected
        assert new["both"] + new["label_only"] + new["head_only"] + new["neither"] == 21478
        for key, name in [("both","link"),("word","word"),("joint","joint"),("full","full")]:
            assert new[key]-old[key] == diff[name+"_gain"]-diff[name+"_loss"]
        assert new["rows"] == s["short/new"]["rows"] + s["long/new"]["rows"] == 1929
    new = a["629"]["stats"]["all/new"]
    assert new["word"] - new["joint"] - new["goodtext_wrongtree"] == 38
    s = a["638"]["stats"]
    z = s["all/total"]
    assert z["word"] == new["word"] + z["up"] - z["down"] == 875
    assert z["joint"] == new["joint"] + z["joint_up"] - z["joint_down"] == 525
    assert (s["all/long"]["joint"],s["all/long"]["n"]) == (0,199)
    c = a["639"]
    assert c["test"]-c["seen"]-c["uncovered"] == c["stats"]["all/any"]["n"] == 2399
    assert c["stats"]["all/any"]["hit"] - c["stats"]["off/any"]["hit"] == 114
    assert a["640"]["neg_error_rank_le3"] == 15
    f = a["641"]["stats"]["focus"]
    assert (2*f["n"]-f["packet_equal"])/(2*f["n"]) == .575
    s = a["642"]["stats"]
    assert [s["focus"][k] for k in ("off","on","flip","joint")] == [20,39,0,38]
    assert [s["pairs"][k] for k in ("packet_before","packet_after","both_on","joint")] == [18,0,19,18]
    assert s["controls"]["n"] == s["controls"]["off"] == s["controls"]["on"] == 80
    for v, word, joint in [("645",863,517),("646",874,525),("647",875,525)]:
        s = a[v]["stats"]
        assert s["web"]["now"] == word == z["word"] + s["web"]["gain"] - s["web"]["regress"]
        assert s["web"]["joint"] == joint and s["long"]["joint"] == 0
        assert s["642/narrow"]["new"]+s["642/wide"]["new"] == 39
    print("Web joint 466 -> 493 -> 525 of 1929. Long 0 of 199.")
    print("Scope contrast, both outputs 19/20. Both outputs, roles and operators 18/20.")

def probe():
    # One event and one vocabulary. Change only the relative scope relation.
    narrow = ["aux","neg","advmod"]
    wide = ["advmod","aux","neg"]
    labels = dict(aux="did",neg="not",advmod="deliberately")
    children = [(TYPES.index(k),4,labels[k],()) for k in narrow]
    row = dict(graph=(0,6,"push",tuple(children)),question=False,
               words="they did not deliberately push it".split())
    for seq,expected in [(narrow,1),(wide,2)]:
        t = dict(heads=[4,4,4,0],types=[TYPES.index(k) for k in seq]+[0],
                 pos=[4 if k=="advmod" else 1 for k in seq]+[6])
        op = classify(t)
        assert op == expected
        assert apply(row,op) == ["they"]+[labels[k] for k in seq]+["push","it"]
        assert apply(row,op) != apply(row,3-op)
        assert apply(dict(row,question=True),op) == row["words"]
    assert classify(dict(heads=[2,0],types=[TYPES.index("neg"),0],pos=[4,6])) == 0
    assert target(["nsubj","iobj"],[2,2]) == 1
    assert target(["nsubj","iobj","obj"],[2,2,2]) is None
    print("Scope reversal, abstention and role guards passed.")

if __name__ == "__main__":
    check()
    probe()
