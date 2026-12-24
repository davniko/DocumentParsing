# R37 · Replaying the additional comparisons

These checks accompany the [generator supervision report](../r37-generator-supervision-2026-12-20.md). Run from the repository root in the pinned local analysis environment, after the commands in [Reproduction](../r37-generator-supervision-2026-12-20.md#reproduction). Use Python with assertions enabled. Both checks are offline and require the retained local receipts. They do not submit any request or write model weights.

## Additional labels, single-weight control, routing and conditional placement

This check reproduces the saved prediction digests and main control results. The first model sees only the earlier development reviews. The gate uses the frozen classifier ID proposals, never the ID count in the reference. The second model and the decoder control share the same fitted trees. Compute hits for the same subsequent targets, using the reference first pair only for the corresponding conditional placement comparison.

```python
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from scripts import probe_r37_links as links
from scripts import r37_generator_expansion as ex
from scripts import r37_links_data as data
from scripts.r37_generator_data import Dataset, partition, historical_groups
from scripts.r37_structure_panels import panels
from scripts.probe_r37_consensus import _vote, _prediction
from scripts.r37_structure_sources import checked
from document_ocr.hashing import canonical_json_sha256

r = Path("docs/r37-generator-supervision-20261220")
prior = Path("docs/r37-relationship-recovery-20261220")
k = Path("artifacts/r37-generator-data-20261220")
refit = json.loads((r / "expansion.json").read_bytes())
control = json.loads((r / "weight-control.json").read_bytes())
inv, graph, draw = data.roster(Path("artifacts/r37-structure-20261220"))
idx = graph["documents"]
dev = draw.train_routine + draw.train_stress
exposure = {
    key: {"equipment": {"source": src}}
    for src, keys in (("development", dev), ("followup", draw.test))
    for key in keys
}
splits = partition(idx, exposure, historical_groups(graph))
fresh = ex.selection(idx, splits, exposure, inv)
pages = data.frames(inv, dev + fresh + draw.test)
training = data.training(draw, pages, panels(inv, graph))
tasks = {"equipment": links.r37_links_equipment, "delivery": links.r37_links_delivery}


def fit():
    return {
        t: module.fit([(pages[key], row) for key, row in training[t].items()])
        for t, module in tasks.items()
    }


def predict(models, keys, label):
    predictions = [
        {t: links._predict(models[t], pages[key], t) for t in tasks}
        for key in keys
    ]
    assert canonical_json_sha256(predictions) == refit["canonical_predictions_sha256"][label]
    return predictions


original = fit()
assert original["equipment"]._single_weight
predict(original, fresh, "fresh")
predict(original, draw.test, "original")
added = ex.expansion(idx, splits, exposure, inv, r / "reviews", refit["expansion_manifest_sha256"])
for key, annotations in added.items():
    for t, row in annotations.items():
        training[t][key] = {f: v for f, v in row.items() if f != "source"}
expanded = fit()
assert not expanded["equipment"]._single_weight
pred = predict(expanded, draw.test, "expanded")
limited = replace(expanded["equipment"], _single_weight=True)
alt = [links._predict(limited, pages[key], "equipment") for key in draw.test]
refs = data.references(prior / "reviews", refit["diagnostic_reference_sha256"], draw, pages)
truth = refs["equipment"]["Final"]
groups = [idx[pdf]["group"] for pdf, _ in draw.test]
for name, part in (("routine", slice(0,39)), ("challenge", slice(39,55))):
    scores = links._summary(alt[part], truth[part], groups[part], "equipment")
    assert scores == control[name]["expanded_with_original_cap"]

# The Flash score commands check all task responses before this comparison.
batch = json.loads((r / "scope.json").read_bytes())
manifest = json.loads(checked(k / "flash-scope/manifest.json", batch["manifest_sha256"]))
routing = json.loads((r / "routing.json").read_bytes())
saved = json.loads(checked(prior / "predictions.json", batch["tree_output_sha256"]))
all_predictions, routed = [], []
for i, key in enumerate(draw.test):
    fn = f"{i}-equipment.json"
    rec = json.loads(checked(k / "flash-scope" / fn, manifest["files"][fn]))
    if rec["status"] != "valid":
        assert i == 50 and rec["status"] == "invalid_structure"
        rec = json.loads(checked(k / "flash-scope-repeat" / fn, routing["retry_sha256"]))
    ans = rec["answer"]
    data.validate_page(pages[key], "equipment", ans)
    votes = _vote("equipment", ans)
    other = _vote("equipment", saved["pages"][i]["equipment"])
    ids = {v[0] for v in votes}
    allow = len(ids) >= 2 and ids == {v[0] for v in other} and not ans["uncertain"]
    prediction = _prediction("equipment", votes)
    all_predictions.append(prediction)
    routed.append(prediction if allow else {"groups": []})
for arm, values in (("recovered", all_predictions), ("routed", routed)):
    s = links._summary(values, truth, groups, "equipment")["by_cutoff"][0]
    assert s == routing["all"][arm]

ds = Dataset(k / "dataset", "543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd")


def pairs(split):
    for bill in ds.documents(split):
        for page in bill["pages"]:
            def center(indices):
                boxes = np.array([page["regions"][i]["box"] for i in indices])
                return (boxes[:, :2].min(0) + boxes[:, 2:].max(0)) / 2

            rows = []
            for group in page["roles"].get("equipment", {}).get("groups", []):
                if group["weight_link_mask"] and not group["fused"]:
                    assert len(group["weight"]) == 1
                    box = page["regions"][group["weight"][0]]["box"]
                    xy = center(group["id"])
                    rows.append((xy, center(group["weight"]) - xy, box))
            if rows:
                yield sorted(rows, key=lambda a: tuple(a[0][::-1]))


prior_xy = np.median([d for page in pairs("train") for _, d, _ in page], axis=0)
hits = Counter()
for page in pairs("diagnostic"):
    delta = page[0][1]
    for xy, _, box in page[1:]:
        for label, change in (("global", prior_xy), ("first", delta)):
            point = xy + change
            hits[label] += int(np.all(point >= box[:2]) and np.all(point < box[2:]))
assert hits == {"global": 17, "first": 40}
print("Verified refits, cap control, retry, repeated-ID routing and conditional placement.")
```

## Paired changes

Cross-check after verifying the four manifests through the offline scorer. For each task, compare unordered whole positive sets on each page. The two high budgets are paired observations from separate calls. Every invalid answer produces an empty proposal set. Reference-empty includes pages with uncertainty. The `_errors` breakdown attributes misses and excess positions only for the true ID sets. Extra predicted IDs are captured by the emitted denominator and the full score reports. This table is the first-pass comparison, excluding the separate manual retry.

```python
"""Pair validated Flash answers on the same references. Run after the four offline audits."""

from collections import Counter
import json
from pathlib import Path

from scripts.probe_r37_consensus import _errors, _vote
from scripts.r37_links_data import indexed
from scripts.r37_structure_sources import checked

root = Path("artifacts/r37-generator-data-20261220")
prior = Path("docs/r37-relationship-recovery-20261220")
report = Path("docs/r37-generator-supervision-20261220")
runs = dict(base="flash", short="flash-high", big="flash-65k", scope="flash-scope")


def read(key, folder, task):
    scores = json.loads((report / f"{key}.json").read_bytes())
    path = root / folder
    manifest = json.loads(checked(path / "manifest.json", scores["manifest_sha256"]))
    receipts = []
    for i in range(55):
        name = f"{i}-{task}.json"
        data = json.loads(checked(path / name, manifest["files"][name]))
        vote = _vote(task, data["answer"]) if data["status"] == "valid" else frozenset()
        receipts.append((data["status"], vote))
    return receipts


def details(task):
    name = "eqFinal.json" if task == "equipment" else "dlFinal.json"
    manifest = json.loads(checked(prior / "reviews" / "references.json",
                                  "01e75767e9fa46a9890b89bb1d4b5f1a332ce738828ee1278b8b4dfb01bbf269"))
    truth = indexed(checked(prior / "reviews" / name, manifest["files"][name]), 55)
    data = {k: read(k, f, task) for k, f in runs.items()}
    counters = {}
    for i, t in enumerate(truth):
        target = _vote(task, t)
        cell = "empty" if not target else "single" if len(target) == 1 else "multiple"
        votes = {k: pairs[i][1] for k, pairs in data.items()}
        for k, v in votes.items():
            c = counters.setdefault(k + "_" + cell, Counter())
            c.update(pages=1, eligible=len(target), emitted=len(v), exact=len(v & target))
            _errors(task, v, target, c)
        for a, b in (("base", "big"), ("short", "big"), ("big", "scope"), ("base", "scope")):
            av, bv = votes[a], votes[b]
            c = counters.setdefault(a + "_to_" + b, Counter())
            c.update(
                gained=len((bv - av) & target),
                lost=len((av - bv) & target),
                shared_exact=len(av & bv & target),
                shared_errors=len((av & bv) - target),
                both_missed=len(target - (av | bv)),
            )
            if data[a][i][0] == "truncated":
                c.update(truncated_before=1, valid_now=int(data[b][i][0] == "valid"),
                         targets_on_truncated=len(target), recovered=len(bv & target))
    return counters


print(json.dumps({t: details(t) for t in ("equipment", "delivery")}, indent=2, sort_keys=True))
```
