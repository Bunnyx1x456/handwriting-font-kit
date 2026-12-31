"""data/samples.pkl only grows: the number of a sample never changes, so selection.py stays valid when new photos are added."""

import pickle
import json
import os
import cfg

F = cfg.path("data", "samples.pkl")
J = cfg.path("data", "done.json")


def load():
    return pickle.load(open(F, "rb")) if os.path.exists(F) else []


def done():
    return json.load(open(J, encoding="utf8")) if os.path.exists(J) else []


def key(*a):
    return json.dumps(a, ensure_ascii=False, default=str, sort_keys=True)


def save(S, D):
    pickle.dump(S, open(F, "wb"))
    json.dump(D, open(J, "w", encoding="utf8"), ensure_ascii=False, indent=0)
