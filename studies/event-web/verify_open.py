"""Recalculate paired CIs, compare saved totals, and test the graph-only interventions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import controls_ed_v615 as first
import contrasts_ed_v617 as second
import contrasts_ed_v619 as third
import contrasts_ed_v621 as fourth
from graph_ed_v604 import TYPES
from binding_ed_v623 import bind, assess_gap
from relative_ed_v624 import test, front_relative
from temporal_ed_v625 import alternative
from order_ed_v605 import ClauseOrder
from frames_ed_v622 import Frames

P = Path(__file__).resolve().parent


def test_binding():
    def node(r, pos, word, *children):
        return TYPES.index(r), pos, word, tuple(sorted(children))

    who = node("nsubj", 2, "ren")
    unit = node("obj", 1, "notes", node("nummod", 10, "six"))
    clause = node("acl", 6, "called", node("mark", 13, "that"),
                  node("nsubj", 2, "rae"), unit, node("advmod", 4, "today"))
    base = node("root", 6, "told", who, node("obj", 1, "actor", clause))
    frames = Frames([], lambda: None)
    table = {"told": 2}
    assert bind(base, {}, frames, definite=True, transfer=True) == (base, "")
    first_pass, edit = bind(base, table, frames, definite=True, transfer=True)
    assert edit == "content" and first_pass != base
    frames.obj["told"]["note"] = 1
    assert bind(base, table, frames, definite=True, transfer=False) == (base, "hold")
    graph, edit = bind(base, table, frames, definite=True, transfer=True)
    assert edit == "relative"
    score = lambda g: assess_gap(g, "actor", "rae", "ren", "called", "notes", "six")
    assert score(base)["misplaced"] and not score(base)["complete"]
    assert score(graph)["complete"] and not score(graph)["misplaced"]
    assert bind(graph, table, frames, definite=True, transfer=True) == (graph, "")
    grammar = ClauseOrder([], lambda: None)
    assert alternative(graph, True, grammar) is None
    alt = alternative(graph, False, grammar)
    assert score(alt["graph"])["complete"]
    assert any(k[2] == "today" for k in alt["graph"][3])
    frames.obj["called"]["note"] = 1
    assert bind(base, table, frames, definite=True, transfer=True)[1] == "content"
    assert test() == 14


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    for path, expected in json.loads((P/"sha256.json").read_bytes()).items():
        assert hashlib.sha256((P/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest() == expected, path
    data = json.loads((P/"open_counts.json").read_bytes())
    assert [len(x) for x in (first.create(), first.exclusions(), second.contrast(),
                             third.contrast(), fourth.contrast())] == [144,12,128,216,120]
    a = data["614"]["web"]
    assert sum(a["tokens"].values()) == 22412
    assert a["groups"]["masked_letters_pair"]["min_error"] == 230
    assert a["groups"]["masked_letters_pair"]["keys"] == 1
    t = data["616"]
    doc = t["docs"]
    assert len(doc) == 318
    rows = [doc[str(i)] for i in sorted(map(int, doc))]
    s = t["stats"]["all"]
    assert sum(map(Counter,rows),Counter()) == Counter(s)
    assert s["n"] == sum(s[k] for k in ("hit","empty","structure","unread","order")) == 1929
    assert s["n"] == sum(t["stats"][k]["n"] for k in ("known","unseen","unsupported","digit","none"))
    assert s["on"] - s["off"] == s["gained"] - s["lost"] == 258
    assert s["on_bag"] - s["off_bag"] == s["off_unk"] - s["on_unk"] == 1373
    assert [s[k] for k in ("off","on","off_and_edges","on_and_edges")] == [460,718,320,464]
    rng = random.Random(616)
    diffs = []
    for _ in range(3000):
        b = rng.choices(rows,k=len(rows))
        diffs.append(sum(r["on"]-r["off"] for r in b)/sum(r["n"] for r in b))
    diffs.sort()
    for p, value in zip((.025,.975),t["ci"],strict=True):
        i,f = divmod(p*(len(diffs)-1),1)
        assert abs(value-(diffs[int(i)]*(1-f)+diffs[int(i)+1]*f)) < 1e-12
    assert (len(t["epoch_loss"]),t["epoch_loss"][-1][1]) == (64,703)
    assert [r["updates"] for r in data["runs"]] == [384,0,0,0]
    assert data["runs"][0]["exposure"] == 703*64
    assert data["617"]["effects"]["pre"]["nom_frame"] == 0
    assert data["617"]["effects"]["pre"]["prop_frame"] == 24
    assert data["619"]["stats"]["gap_count_2"]["broken"] == 11
    assert data["620"]["stats"]["all_positive_2"]["joint"] == 129
    assert [data["621"]["stats"]["positive_"+str(i)]["joint"] for i in range(3)] == [9,47,66]
    assert data["622"]["stats"]["positive_2"]["joint"] == 79
    b = data["623"]["stats"]
    assert [b["positive_"+str(i)]["joint"] for i in range(5)] == [79,79,89,79,89]
    assert [b["gaps_"+str(i)]["complete"] for i in range(5)] == [0,0,0,20,20]
    assert data["624"]["stats"]["gaps"]["joint"] == 0
    assert data["625"]["stats"]["gaps_1"]["joint"] == 20
    assert data["625"]["stats"]["web"]["alternative"] == 0
    d = data["delta"]["stats"]
    assert data["delta"]["same"] and (d["all"]["on"],d["all"]["joint"]) == (720,466)
    assert (d["long"]["on"],d["long"]["joint"]) == (7,0)
    test_binding()
    print("PASS V614-625 hashes, aggregates, 318-document resampling, authored panels and role transfer.")
    print("Observed development set. Alternative time readings are separate.")


if __name__ == "__main__":
    main()