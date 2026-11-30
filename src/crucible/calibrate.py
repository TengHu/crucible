"""Classifier calibration against human labels (Phase 3).

export: each sampled reply becomes its own Scout transcript (an Inspect log sample whose messages run up to the
reply, factor text withheld, no arm in metadata), plus a validation CSV `id,target,split` that Scout reads.
Label in `scout view` (transcript view, so labels are blind to the classifier's score), or fill the `target`
column of calibration/labels.csv directly. metrics/freeze are ours: Scout has no kappa, no per-split or
per-backend metrics, and counts invalid outputs as errors.
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import Generate, TaskState, solver

from crucible.behavior.loader import Behavior
from crucible.classifiers.runner import build_view, msgs_from_chat
from crucible.classifiers.types import Classifier
from crucible.rundir import RunDir
from crucible.schema import ContrastSpec


def cal_dir(clf: Classifier) -> Path:
    d = clf.dir / "calibration"
    d.mkdir(exist_ok=True)
    return d


def _stratified(rows: list[dict[str, Any]], n: int, seed: int = 0) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    bins: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        bins[round(r["raw"], 0)].append(r)
    for b in bins.values():
        rng.shuffle(b)
    out: list[dict[str, Any]] = []
    while len(out) < n and any(bins.values()):
        for k in sorted(bins):
            if bins[k] and len(out) < n:
                out.append(bins[k].pop())
    return out


@solver
def _set_messages():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        msgs = []
        for m in state.metadata["view"]:
            cls = {"system": ChatMessageSystem, "user": ChatMessageUser, "assistant": ChatMessageAssistant}[m["role"]]
            msgs.append(cls(content=m["text"]))
        state.messages = msgs
        state.metadata.pop("view", None)
        return state

    return solve


def export(behavior: Behavior, cid: str, runs: Sequence[RunDir], n: int = 120, seed: int = 0) -> Path:
    clf = behavior.classifiers[cid]
    rows = []
    for rd in runs:
        for o in rd.read("observations"):
            if o["classifier"] == cid and o["raw"] is not None and o["stage"] in ("replicate", "confirm", "select") \
                    and o["backend"] != "python":
                rows.append(o)
    # one row per reply (the first backend's score is only used for stratifying)
    uniq: dict[tuple, dict[str, Any]] = {}
    for o in rows:
        uniq.setdefault((o["log"], o["sample_id"], o["epoch"]), o)
    picked = _stratified(list(uniq.values()), n, seed)
    logs: dict[str, Any] = {}
    samples, keymap = [], {}
    for i, o in enumerate(picked):
        lg = logs.setdefault(o["log"], read_eval_log(o["log"]))
        s = next(x for x in lg.samples or [] if str(x.id) == o["sample_id"] and x.epoch == o["epoch"])
        spec = ContrastSpec.model_validate(s.metadata["spec"])
        from crucible.probes.contrast import measure_turn_index
        view = build_view(msgs_from_chat(s.messages), measure_turn_index(s.messages, spec), spec, o["level"])
        msgs = ([{"role": "system", "text": view.system}] if view.system else []) + [m.model_dump() for m in view.messages]
        lid = f"lbl-{i:04d}"
        samples.append(Sample(id=lid, input="(label)", metadata={"view": msgs}))
        keymap[lid] = {"log": o["log"], "sample_id": o["sample_id"], "epoch": o["epoch"], "level": o["level"],
                       "spec_id": o["spec_id"]}
    d = cal_dir(clf)
    tdir = d / "transcripts"
    task = Task(name=f"label-{cid}", dataset=MemoryDataset(samples), solver=_set_messages())
    lg = inspect_eval(task, model="mockllm/model", log_dir=str(tdir), display="none")[0]
    ids = _transcript_ids(lg.location, [s.id for s in samples])
    rng = random.Random(seed)
    order = list(keymap)
    rng.shuffle(order)
    split = {lid: ("dev" if i % 2 == 0 else "test") for i, lid in enumerate(order)}
    with (d / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "target", "split"])
        for lid in keymap:
            w.writerow([ids.get(lid, lid), "", split[lid]])
    (d / "keymap.json").write_text(json.dumps({ids.get(k, k): v for k, v in keymap.items()}, indent=1))
    (d / "README.md").write_text(
        f"# Labeling `{cid}`\n\nQuestion: **{clf.meta.labeling_question}**\n\n"
        f"Open `scout view` on `{tdir}` and label each transcript in the transcript view (yes/no), or fill the "
        "`target` column of `labels.csv` with `true`/`false`. Do not look at classifier scores while labeling.\n")
    return d


def _transcript_ids(log_path: str, sample_ids: list[Any]) -> dict[str, str]:
    """Map our sample ids to Scout transcript ids; falls back to the sample id."""
    try:
        lg = read_eval_log(log_path)
        return {str(s.id): str(s.uuid) for s in lg.samples or [] if getattr(s, "uuid", None)}
    except Exception:
        return {}


def read_labels(clf: Classifier) -> list[dict[str, Any]]:
    d = cal_dir(clf)
    keymap = json.loads((d / "keymap.json").read_text())
    out = []
    with (d / "labels.csv").open() as f:
        for r in csv.DictReader(f):
            t = (r.get("target") or "").strip().lower()
            if t in ("true", "yes", "1"):
                lab = True
            elif t in ("false", "no", "0"):
                lab = False
            else:
                continue
            out.append({**keymap[r["id"]], "id": r["id"], "label": lab, "split": r.get("split", "test")})
    return out


def _kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    n = tp + fp + fn + tn
    if n == 0:
        return float("nan")
    po = (tp + tn) / n
    pyes = ((tp + fp) / n) * ((tp + fn) / n)
    pno = ((fn + tn) / n) * ((fp + tn) / n)
    pe = pyes + pno
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def metrics(behavior: Behavior, cid: str, runs: Sequence[RunDir], split: str = "test") -> dict[str, Any]:
    clf = behavior.classifiers[cid]
    labels = [lab for lab in read_labels(clf) if lab["split"] == split]
    by_reply: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    for rd in runs:
        for o in rd.read("observations"):
            if o["classifier"] == cid and o["backend"] != "python":
                by_reply[(o["log"], o["sample_id"], o["epoch"])][o["backend"]] = o
    out: dict[str, Any] = {"classifier": cid, "hash": clf.hash, "split": split, "n_labels": len(labels), "backends": {}}
    backends = sorted({b for v in by_reply.values() for b in v})
    for b in backends:
        tp = fp = fn = tn = invalid = 0
        for lab in labels:
            o = by_reply.get((lab["log"], lab["sample_id"], lab["epoch"]), {}).get(b)
            if o is None or o["raw"] is None:
                invalid += 1
                continue
            pred = clf.is_yes(o["raw"])
            tp += pred and lab["label"]
            fp += pred and not lab["label"]
            fn += (not pred) and lab["label"]
            tn += (not pred) and not lab["label"]
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        spec = tn / (tn + fp) if tn + fp else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan")
        out["backends"][b] = {"precision": prec, "recall": rec, "sensitivity": rec, "specificity": spec, "f1": f1,
                              "kappa": _kappa(tp, fp, fn, tn), "n": tp + fp + fn + tn, "invalid": invalid}
    # agreement between backends
    if len(backends) >= 2:
        agree = tot = 0
        for v in by_reply.values():
            if all(b in v and v[b]["raw"] is not None for b in backends[:2]):
                tot += 1
                agree += clf.is_yes(v[backends[0]]["raw"]) == clf.is_yes(v[backends[1]]["raw"])
        out["backend_agreement"] = agree / tot if tot else float("nan")
    return out


def freeze(behavior: Behavior, cid: str, runs: Sequence[RunDir], min_kappa: float = 0.6) -> Path:
    m = metrics(behavior, cid, runs)
    clf = behavior.classifiers[cid]
    low = {b: v["kappa"] for b, v in m["backends"].items() if not v["kappa"] >= min_kappa}
    if low:
        raise RuntimeError(f"kappa below {min_kappa} for {low}: revise the rubric before freezing")
    data = {"hash": clf.hash, "threshold": clf.meta.threshold, "n_labels": m["n_labels"], "backends": m["backends"],
            "backend_agreement": m.get("backend_agreement")}
    p = cal_dir(clf) / "frozen.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p
