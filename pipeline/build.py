"""Build the smell and taste explainer data.

Steps
  1. Smell vectors s (15 odor categories) from FlavorDB molecules, each molecule
     weighted by its potency, 1 / odor detection threshold (Abraham et al. 2012,
     imputed where missing).
  2. Taste vectors t (sweet, sour, salty, bitter, umami) from taste compounds,
     each weighted by 1 / taste detection threshold.
  3. Congruence matrix C (15 x 5) from recipe co-occurrence (positive PMI).
  4. Gains g and h fitted to published effect sizes.
  5. Write data/out/*.csv and data/out/model.json for the page.

Run:  python3 -I pipeline/build.py [raw_dir] [out_dir]
"""
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "raw")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "out")
CUR = os.path.join(ROOT, "data", "curated")
os.makedirs(OUT, exist_ok=True)

TASTES = ["sweet", "sour", "salty", "bitter", "umami"]

# Modelling constants (see README, "Choices and defaults")
C0_PPM = 0.01          # nominal concentration of every listed odor molecule, ppm
MIN_MOLECULES = 8      # foods with fewer FlavorDB molecules are dropped
UMAMI_FREE_FRACTION = 0.005  # free / total glutamate when no curated value exists
BITTER_PRESENCE_UNITS = 0.25  # threshold units per BitterDB molecule present (most sit below threshold)


def read_csv(path, **kw):
    with open(path, encoding=kw.pop("encoding", "utf-8-sig"), newline="") as f:
        return list(csv.DictReader(f, **kw))


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- inputs
foods = read_csv(os.path.join(CUR, "foods.csv"))
desc_rows = read_csv(os.path.join(CUR, "descriptor_map.csv"))
CATS = [r["category"] for r in desc_rows]
CAT_LABEL = {r["category"]: r["label"] for r in desc_rows}
KW2CAT = {}
for r in desc_rows:
    for k in r["keywords"].split(";"):
        KW2CAT[k.strip().lower()] = r["category"]

fdb = os.path.join(RAW, "flavordb-molecules", "data")
molecules = {r["pubchem_id"]: r for r in read_csv(os.path.join(fdb, "molecules.csv"))}
entity_mols = defaultdict(set)
with open(os.path.join(fdb, "food_molecule_pairs.csv"), encoding="utf-8-sig", newline="") as f:
    rd = csv.reader(f)
    next(rd)
    for row in rd:
        entity_mols[row[1]].add(row[4])

# ---------------------------------------------------------------- odor thresholds
ab = read_csv(os.path.join(RAW, "pyrfume-data", "abraham_2012", "behavior.csv"))
logpot_known = {}
for r in ab:
    try:
        logpot_known[r["Stimulus"]] = float(r["Log (1/ODT)"])  # ODT in ppm
    except ValueError:
        pass


def mol_features(m):
    def num(k, d=0.0):
        try:
            return float(m.get(k) or d)
        except ValueError:
            return d
    smi = m.get("smile") or ""
    fg = (m.get("functional_groups") or "").lower()
    return [
        1.0,
        num("molecular_weight") / 100.0,
        num("xlogp"),
        num("hbd_count"),
        num("hba_count"),
        num("num_rotatablebonds"),
        num("complexity") / 100.0,
        1.0 if "S" in smi.replace("Si", "") else 0.0,      # sulfur
        1.0 if "pyrazine" in fg else 0.0,
        1.0 if "aldehyde" in fg else 0.0,
        1.0 if "carboxylic acid" in fg and "ester" not in fg else 0.0,
        1.0 if "phenol" in fg else 0.0,
        1.0 if "lactone" in fg else 0.0,
    ]


train = [(mol_features(molecules[c]), y) for c, y in logpot_known.items() if c in molecules]
X = np.array([t[0] for t in train])
Y = np.array([t[1] for t in train])
ridge = 1.0
I = np.eye(X.shape[1]); I[0, 0] = 0
beta = np.linalg.solve(X.T @ X + ridge * I, X.T @ Y)
# 5-fold cross-validated R^2 of the imputation model
rng = np.random.default_rng(0)
idx = rng.permutation(len(Y)); folds = np.array_split(idx, 5); pred = np.zeros_like(Y)
for fo in folds:
    tr = np.setdiff1d(idx, fo)
    b = np.linalg.solve(X[tr].T @ X[tr] + ridge * I, X[tr].T @ Y[tr])
    pred[fo] = X[fo] @ b
cv_r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
log(f"odor thresholds: {len(Y)} measured (Abraham 2012) in FlavorDB; imputation CV R2 = {cv_r2:.2f}")


def logpot(cid):
    if cid in logpot_known:
        return logpot_known[cid], "measured"
    return float(np.clip(np.array(mol_features(molecules[cid])) @ beta, Y.min(), Y.max())), "imputed"


def odor_categories(m):
    cats = []
    for term in (m.get("flavor_profile") or "").lower().split("@"):
        c = KW2CAT.get(term.strip())
        if c and c not in cats:
            cats.append(c)
    return cats


# How specific a molecule is to a food: FlavorDB lists about 100 generic molecules
# for nearly every plant, so each molecule is also weighted by log(N / foods listing it).
DF = Counter(c for cids in entity_mols.values() for c in cids)
N_ENT = len(entity_mols)


def specificity(cid):
    return math.log(N_ENT / max(DF.get(cid, 1), 1))


def molecule_weight(cid):
    """Perceived strength of one molecule at the nominal concentration C0_PPM:
    log2(1 + C0 / ODT), i.e. log2(1 + C0 * potency), times its specificity."""
    return math.log2(1.0 + C0_PPM * 10 ** logpot(cid)[0]) * specificity(cid)


def smell_raw_from_molecules(cids, use_specificity=True):
    v = np.zeros(len(CATS))
    for cid in cids:
        m = molecules.get(cid)
        if not m:
            continue
        cats = odor_categories(m)
        if not cats:
            continue
        w = molecule_weight(cid) if use_specificity else math.log2(1.0 + C0_PPM * 10 ** logpot(cid)[0])
        for c in cats:
            v[CATS.index(c)] += w / len(cats)
    return v


def compress(x):
    return np.log2(1.0 + np.maximum(x, 0.0))


# ---------------------------------------------------------------- USDA nutrients
NUT = {"210": "sucrose", "211": "glucose", "212": "fructose", "213": "lactose", "214": "maltose",
       "307": "sodium_mg", "262": "caffeine_mg", "263": "theobromine_mg", "515": "glutamic_g"}
wanted = {f["usda_ndb"] for f in foods}
usda = defaultdict(dict)
with open(os.path.join(RAW, "usda-sqlite", "data", "NUT_DATA.txt"), encoding="latin-1") as f:
    for line in f:
        p = line.split("^")
        ndb, nid = p[0].strip("~"), p[1].strip("~")
        if ndb in wanted and nid in NUT:
            usda[ndb][NUT[nid]] = float(p[2] or 0)

tc = read_csv(os.path.join(CUR, "taste_compounds.csv"))
THR = {r["compound"]: (float(r["threshold_pct_w_v"]) if r["threshold_pct_w_v"] else None,
                       float(r["potency_relative"])) for r in tc}


def taste_tav(food, ent_cids):
    n = usda[food["usda_ndb"]]
    tav = dict.fromkeys(TASTES, 0.0)
    detail = {}
    for sug in ["sucrose", "fructose", "glucose", "maltose", "lactose"]:
        thr, rel = THR[sug]
        tav["sweet"] += n.get(sug, 0.0) * rel / thr
    nacl = n.get("sodium_mg", 0.0) * 2.54 / 1000.0
    tav["salty"] = nacl / THR["sodium chloride"][0]
    acid = float(food["organic_acid_g_100g"] or 0.0)
    tav["sour"] = acid / THR["organic acids (citric equivalent)"][0]
    if food["free_glutamate_mg_100g"]:
        glu = float(food["free_glutamate_mg_100g"]) / 1000.0
        detail["glutamate_source"] = "curated"
    else:
        glu = n.get("glutamic_g", 0.0) * UMAMI_FREE_FRACTION
        detail["glutamate_source"] = "0.5% of total"
    tav["umami"] = glu / THR["free glutamate"][0]
    # BitterDB molecules count by presence, scaled by specificity (a molecule listed for
    # nearly every plant, such as kaempferol, says little about this food)
    bitter_units = sum(specificity(c) / math.log(N_ENT) for c in ent_cids
                       if molecules.get(c, {}).get("bitter") == "1")
    n_bitter = sum(1 for c in ent_cids if molecules.get(c, {}).get("bitter") == "1")
    tav["bitter"] = (n.get("caffeine_mg", 0.0) / 1000.0 / THR["caffeine"][0]
                     + n.get("theobromine_mg", 0.0) / 1000.0 / THR["theobromine"][0]
                     + BITTER_PRESENCE_UNITS * bitter_units)
    detail["n_bitter_molecules"] = n_bitter
    return np.array([tav[k] for k in TASTES]), detail


# ---------------------------------------------------------------- food vectors
rows, S, T, kept = [], [], [], []
n_measured = n_imputed = 0
for fd in foods:
    cids = entity_mols.get(fd["flavordb_entity"], set())
    if len(cids) < MIN_MOLECULES:
        log(f"  dropped {fd['id']}: only {len(cids)} FlavorDB molecules")
        continue
    for c in cids:
        if c in molecules and odor_categories(molecules[c]):
            if c in logpot_known:
                n_measured += 1
            else:
                n_imputed += 1
    s = smell_raw_from_molecules(cids)
    tavs, detail = taste_tav(fd, cids)
    t = compress(tavs)
    S.append(s); T.append(t); kept.append(fd)
    rows.append({"id": fd["id"], "label": fd["label"], "n_molecules": len(cids), **detail,
                 **{f"s_{c}": round(float(x), 3) for c, x in zip(CATS, s)},
                 **{f"t_{k}": round(float(x), 3) for k, x in zip(TASTES, t)},
                 **{f"tav_{k}": round(float(x), 1) for k, x in zip(TASTES, tavs)}})
S = np.array(S); T = np.array(T)
SMELL_SCALE = 10.0 / float(np.percentile(S, 99))   # put smells on a 0-10 scale like tastes
S = S * SMELL_SCALE
for r, s in zip(rows, S):
    r.update({f"s_{c}": round(float(x), 3) for c, x in zip(CATS, s)})
log(f"foods kept: {len(kept)}; molecule-food links with odor words: {n_measured} measured threshold, {n_imputed} imputed")

with open(os.path.join(OUT, "food_vectors.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- congruence C
alias = {}
for i, fd in enumerate(kept):
    for a in fd["recipe_names"].split():
        alias[a] = i
recipes = []
with open(os.path.join(RAW, "flavor-network", "Recipes.csv")) as f:
    for line in f:
        parts = line.strip().split(",")
        idxs = sorted({alias[x] for x in parts[1:] if x in alias})
        if idxs:
            recipes.append((parts[0], idxs))
M = np.zeros((len(CATS), len(TASTES)))
for _, idxs in recipes:
    sR = S[idxs].sum(axis=0)
    tR = T[idxs].sum(axis=0)
    M += np.outer(sR, tR)
P = M / M.sum()
PMI = np.log(P / np.outer(P.sum(axis=1), P.sum(axis=0)))
# Positive PMI: pairs that meet more often than chance shift each other; pairs that
# meet less often than chance get 0 (the agreed design has no suppression term).
C = np.maximum(PMI, 0.0)
use_counts = Counter(i for _, idxs in recipes for i in idxs)
log(f"recipes used: {len(recipes)} (of 56,498); C range {C.min():.2f} to {C.max():.2f}")

for name, mat in [("congruence_C.csv", C), ("congruence_signed_pmi.csv", PMI)]:
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["smell_category"] + TASTES)
        for c, r in zip(CATS, mat):
            w.writerow([c] + [round(float(x), 4) for x in r])

# ---------------------------------------------------------------- fit g and h
L_ODOR = float(np.median(np.linalg.norm(S, axis=1)))  # "moderate" odor = median food smell strength (vector length)


def odor_stimulus(kind, ref):
    if kind == "food":
        v = S[[f["id"] for f in kept].index(ref)].copy()
    elif kind == "molecule":
        v = smell_raw_from_molecules([ref], use_specificity=False)
    elif kind == "category":
        v = np.zeros(len(CATS)); v[CATS.index(ref)] = 1.0
    v = v / np.linalg.norm(v) * L_ODOR
    return v


TTHR = {"sweet": THR["sucrose"][0], "salty": THR["sodium chloride"][0],
        "sour": THR["organic acids (citric equivalent)"][0], "bitter": THR["caffeine"][0],
        "umami": THR["free glutamate"][0]}


def taste_stimulus(taste, pct):
    v = np.zeros(len(TASTES)); v[TASTES.index(taste)] = compress(pct / TTHR[taste])
    return v


effects = read_csv(os.path.join(CUR, "effect_sizes.csv"))
fit_rows = {"odor_to_taste": [], "taste_to_odor": []}
checks = []
for e in effects:
    s0 = odor_stimulus(e["odor_kind"], e["odor_ref"])
    t0 = taste_stimulus(e["taste"], float(e["taste_pct"]))
    if e["direction"] == "odor_to_taste":
        k = TASTES.index(e["target"])
        x = float((C.T @ s0)[k] / t0[k])           # predicted relative change per unit g
        obs = e["observed"]
        if obs.startswith("conc:"):                  # concentration-equivalent effect
            frac = float(obs.split(":")[1])
            pct = float(e["taste_pct"])
            lo = compress(pct * (1 - frac) / TTHR[e["taste"]])
            obs_rel = float((t0[k] - lo) / lo)
        elif obs in "+-":
            obs_rel = obs
        else:
            obs_rel = float(obs)
    else:
        p = s0 / L_ODOR                     # unit vector: the odor's own quality
        if e["taste_pct_to"]:
            t1 = taste_stimulus(e["taste"], float(e["taste_pct_to"]))
            dt = t1 - t0
        else:
            dt = t0
        x = float((C @ dt) @ p / L_ODOR)     # shift along the odor's own direction, relative
        obs_rel = float(e["observed"]) if e["observed"] not in "+-" else e["observed"]
    rec = {"id": e["id"], "use": e["use"], "direction": e["direction"], "x": x, "observed": obs_rel,
           "source": e["source"], "note": e["note"], "odor": f"{e['odor_kind']}:{e['odor_ref']}",
           "target": e["target"]}
    if e["use"] == "fit":
        fit_rows[e["direction"]].append(rec)
    else:
        checks.append(rec)

gains = {}
for d, key in [("odor_to_taste", "g"), ("taste_to_odor", "h")]:
    xs = np.array([r["x"] for r in fit_rows[d]]); ys = np.array([r["observed"] for r in fit_rows[d]])
    gain = float(xs @ ys / (xs @ xs))
    ss_res = float(((ys - gain * xs) ** 2).sum()); ss_tot = float(((ys - ys.mean()) ** 2).sum())
    gains[key] = {"value": gain, "n": int(len(xs)), "r2_vs_mean": 1 - ss_res / ss_tot if ss_tot else None,
                  "rmse": math.sqrt(ss_res / len(xs))}
    for r in fit_rows[d]:
        r["predicted"] = gain * r["x"]
    log(f"{key} = {gain:.4f} from {len(xs)} effects; RMSE {gains[key]['rmse']:.2f}")

for r in checks:
    r["predicted"] = gains["g"]["value"] * r["x"]
    want = 1 if r["observed"] == "+" else -1
    r["sign_ok"] = bool(np.sign(r["predicted"]) == want)
n_ok = sum(r["sign_ok"] for r in checks)
log(f"direction checks: {n_ok} of {len(checks)} signs match")

with open(os.path.join(OUT, "fit_report.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "use", "direction", "odor", "target", "observed_rel_change", "predicted_rel_change", "sign_ok", "source", "note"])
    for r in fit_rows["odor_to_taste"] + fit_rows["taste_to_odor"] + checks:
        obs = r["observed"] if isinstance(r["observed"], str) else round(r["observed"], 3)
        w.writerow([r["id"], r["use"], r["direction"], r["odor"], r["target"], obs,
                    round(r["predicted"], 3), r.get("sign_ok", ""), r["source"], r["note"]])

# ---------------------------------------------------------------- export for the page
pair_strength = {i: use_counts[i] for i in range(len(kept))}
model = {
    "tastes": TASTES,
    "smells": CATS,
    "smell_labels": [CAT_LABEL[c] for c in CATS],
    "C": [[round(float(x), 4) for x in r] for r in C],
    "PMI": [[round(float(x), 4) for x in r] for r in PMI],
    "g": round(gains["g"]["value"], 5),
    "h": round(gains["h"]["value"], 5),
    "fit": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in gains.items()},
    "fit_rows": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "x"}
                 for r in fit_rows["odor_to_taste"] + fit_rows["taste_to_odor"] + checks],
    "foods": [{"id": fd["id"], "label": fd["label"], "recipes": pair_strength[i],
               "s": [round(float(x), 3) for x in S[i]], "t": [round(float(x), 3) for x in T[i]]}
              for i, fd in enumerate(kept)],
    "meta": {"recipes_used": len(recipes), "foods": len(kept), "odor_threshold_cv_r2": round(float(cv_r2), 3),
             "odor_thresholds_measured": int(len(Y)), "links_measured": n_measured, "links_imputed": n_imputed,
             "moderate_odor_level": round(L_ODOR, 3), "c0_ppm": C0_PPM, "direction_checks_ok": n_ok,
             "direction_checks": len(checks)},
}
with open(os.path.join(OUT, "model.json"), "w") as f:
    json.dump(model, f, separators=(",", ":"))
log("wrote", OUT)
