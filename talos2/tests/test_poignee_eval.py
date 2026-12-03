"""poignee/arlann (Claude, PC Arlann) : evaluation sur portes jamais vues (2 portes, rapide)."""
import json

import pytest

from talos2.poignee.evaluation import SEED0, classify, load_params, main, summarize
from talos2.poignee.sequence import Params



def test_classify_and_summarize():
    base = dict(fell=False, success=False, max_handle_deg=10.0, max_door_deg=5.0, handle_unlock_deg=20.0)
    assert classify(dict(base, fell=True)) == "chute"
    assert classify(dict(base, success=True, max_door_deg=40.0)) == "succes"
    assert classify(base) == "bequille pas assez abaissee"
    assert classify(dict(base, max_handle_deg=25.0)) == "porte pas poussee"
    rows = [dict(base, issue="chute", fell=True), dict(base, issue="succes", success=True, max_door_deg=40.0)]
    s = summarize(rows)
    assert s["taux_succes"] == 0.5 and s["chutes"] == 1 and s["issues"] == {"chute": 1, "succes": 1}


def test_load_params_both_formats(tmp_path):
    d = Params().dict()
    (tmp_path / "a.json").write_text(json.dumps({"score": 1.0, "params": d}))
    (tmp_path / "b.json").write_text(json.dumps(d))
    assert load_params(str(tmp_path / "a.json")) == load_params(str(tmp_path / "b.json")) == Params()


@pytest.mark.slow
def test_evaluation_two_doors(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(Params().dict()))
    main(["--params", str(p), "--portes", "2", "--procs", "2", "--videos", "0", "--out", str(tmp_path)])
    res = json.load(open(tmp_path / "evaluation.json", encoding="utf-8"))
    assert res["portes"] == 2 and res["graines_portes"] == [SEED0, SEED0 + 1]
    assert sum(res["issues"].values()) == 2
