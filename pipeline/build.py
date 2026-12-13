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
NUT = {"269": "sugars_total", "210": "sucrose", "211": "glucose", "212": "fructose", "213": "lactose", "214": "maltose",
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

    sugars = ["sucrose", "fructose", "glucose", "maltose", "lactose"]
    listed = sum(n.get(sug, 0.0) for sug in sugars)
    total = n.get("sugars_total", 0.0)
    if listed >= 0.8 * total:
        for sug in sugars:
            thr, rel = THR[sug]
            tav["sweet"] += n.get(sug, 0.0) * rel / thr
        detail["sugar_source"] = "individual sugars"
    else:
        # USDA lists only total sugars for many foods (orange, fig, beet): count them as sucrose
        tav["sweet"] = total / THR["sucrose"][0]
        detail["sugar_source"] = "total sugars as sucrose"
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
# FlavorDB gives about 14 foods (most cheeses, several nuts and legumes) only one shared
# generic molecule list, so their smell says nothing about the food. Drop any food whose
# smell direction is nearly identical (cosine > 0.995) to that of 3 or more other foods.
U = S / np.linalg.norm(S, axis=1, keepdims=True)
generic = ((U @ U.T) > 0.995).sum(axis=1) >= 4      # counts itself
for i in np.where(generic)[0]:
    log(f"  dropped {kept[i]['id']}: generic FlavorDB smell profile")
keep_idx = np.where(~generic)[0]
S, T = S[keep_idx], T[keep_idx]
kept = [kept[i] for i in keep_idx]; rows = [rows[i] for i in keep_idx]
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

# ---------------------------------------------------------------- fit the interaction
# Smell to taste. A smell acts like a small amount of the tastes it usually comes
# with in recipes (a "phantom" taste, p = C^T s). That phantom taste then suppresses
# other tastes the way real tastes suppress each other in mixtures (matrix K, from
# Keast and Breslin 2003), scaled by lam = 1 (K taken at face value, not tuned).
# Only borrowed sweetness and bitterness suppress, the two with odor evidence, and a
# family's borrowed taste holds back only tastes that family goes with less (see
# o2t_matrix), so a smell's own main lift is not cancelled.
# Only citrus smells make a phantom sour taste: sourness meets nearly every fruity,
# dairy and woody smell in recipes because vinegar, citrus juice and wine are
# everywhere, and no study found those smells raising sourness.
#   t' = t + g * E^T s,  E = o2t_matrix(lam), which is (C*G) (I - lam*K)^T before the rule
# Taste to smell. Only the pairs with evidence lift aroma: sugar lifts every smell it
# pairs with in recipes, salt and MSG lift savory smells only, acid lifts fruity smells
# only, bitter lifts nothing (data/curated/taste_to_smell.csv).
#   s' = s + H t,  H[j,k] = h_k * C[j,k] * gate[j,k]
L_ODOR = float(np.median(np.linalg.norm(S, axis=1)))  # "moderate" odor = median food smell strength (vector length)

sup = {r["target"]: r for r in read_csv(os.path.join(CUR, "taste_suppression.csv"))}
K = np.array([[float(sup[tk][src]) for src in TASTES] for tk in TASTES])
# A borrowed taste suppresses others only where an odor study showed it: sweet- and
# bitter-smelling odors (data/curated/borrowed_taste_suppression.csv).
bts = {r["borrowed_taste"]: r["suppresses"] == "yes" for r in read_csv(os.path.join(CUR, "borrowed_taste_suppression.csv"))}
K = K * np.array([1.0 if bts[src] else 0.0 for src in TASTES])[None, :]
# ...and only on the tastes such an odor was shown to lower (the holds_back column):
# borrowed sweetness holds back sourness and bitterness, borrowed bitterness holds back sweetness.
hold = {r["borrowed_taste"]: set(filter(None, r["holds_back"].split("+")))
        for r in read_csv(os.path.join(CUR, "borrowed_taste_suppression.csv"))}
for src in TASTES:
    for tk in TASTES:
        if tk not in hold[src]:
            K[TASTES.index(tk), TASTES.index(src)] = 0.0
t2s = {r["taste"]: r for r in read_csv(os.path.join(CUR, "taste_to_smell.csv"))}
GATE = np.zeros((len(CATS), len(TASTES)))
for k, tk in enumerate(TASTES):
    lifts = t2s[tk]["lifts"]
    if lifts == "all":
        GATE[:, k] = 1.0
    elif lifts != "none":
        for c in lifts.split(";"):
            GATE[CATS.index(c), k] = 1.0
G_O2T = np.ones((len(CATS), len(TASTES)))   # which smells make a phantom taste
G_O2T[:, TASTES.index("sour")] = 0.0
G_O2T[CATS.index("citrus"), TASTES.index("sour")] = 1.0
CP = C * G_O2T
LAM = 1.0
H_REL = np.array([0.0 if t2s[tk]["gain"] == "0" else 0.5 if t2s[tk]["gain"].startswith("half") else 1.0
                  for tk in TASTES])  # h_k relative to h_sweet
UMAMI_OWN = t2s["umami"]["gain"].startswith("fitted")  # MSG strength fitted on its own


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
    """One taste, or several joined by '+' (e.g. 'sweet+sour' with levels '4+0.8')."""
    v = np.zeros(len(TASTES))
    for t, x in zip(str(taste).split("+"), str(pct).split("+")):
        v[TASTES.index(t)] = compress(float(x) / TTHR[t])
    return v


effects = read_csv(os.path.join(CUR, "effect_sizes.csv"))
recs = []
for e in effects:
    s0 = odor_stimulus(e["odor_kind"], e["odor_ref"])
    t0 = taste_stimulus(e["taste"], e["taste_pct"])
    obs = e["observed"]
    rec = {"id": e["id"], "use": e["use"], "direction": e["direction"], "source": e["source"], "note": e["note"],
           "odor": f"{e['odor_kind']}:{e['odor_ref']}", "target": e["target"], "taste": e["taste"], "s0": s0, "t0": t0}
    if e["direction"] == "odor_to_taste":
        k = TASTES.index(e["target"]); rec["k"] = k
        if obs.startswith("conc:"):                  # concentration-equivalent effect
            frac = float(obs.split(":")[1]); pct = float(e["taste_pct"])
            lo = compress(pct * (1 - frac) / TTHR[e["taste"]])
            obs = float((t0[k] - lo) / lo)
    else:
        rec["dt"] = (taste_stimulus(e["taste"], e["taste_pct_to"]) - t0) if e["taste_pct_to"] else t0
        rec["p"] = s0 / L_ODOR               # unit vector: the odor's own quality
    rec["observed"] = obs if obs in ("+", "-") else float(obs)
    recs.append(rec)


def o2t_matrix(lam, Cm=None):
    """15 x 5: change of each taste per unit g from one unit of each smell family.
    Each family lends the tastes it goes with (row of Cm). Its borrowed sweetness or
    bitterness then holds back another taste (lam * K), but only a taste that the
    family goes with less than the one holding it back, so a smell's own main lift
    wins: citrus goes with sourness more than sweetness, so lemon's citrus smell
    raises sourness instead of its borrowed sweetness holding sourness back.
      supp[f, k] = lam * sum_j K[k, j] * lift[f, j] * [lift[f, j] > lift[f, k]]"""
    Cm = CP if Cm is None else Cm
    lift = Cm
    dom = lift[:, None, :] > lift[:, :, None]            # [f, k, j]: j outranks k in family f
    supp = lam * np.einsum("kj,fj,fkj->fk", K, lift, dom)
    return lift - supp


def o2t_terms(r, lam, Cm=None):
    """Relative change of the target taste per unit g (specific) and per unit a (general)."""
    k = r["k"]
    spec = (o2t_matrix(lam, Cm).T @ r["s0"])[k] / r["t0"][k]
    return float(spec), float(np.linalg.norm(r["s0"]) / L_ODOR)


def t2o_term(r, Hm):
    """Relative change of the odor along its own direction per unit h."""
    return float((Hm @ r["dt"]) @ r["p"] / L_ODOR)


def lsq(X, y, nonneg=True):
    X = np.atleast_2d(np.asarray(X, float)); y = np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    if nonneg and (beta < 0).any():          # tiny active-set step: drop negative terms
        keep = beta > 0
        beta = np.zeros_like(beta)
        if keep.any():
            beta[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    return beta


def stats(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    ss_res = float(((y - yhat) ** 2).sum()); ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"rmse": math.sqrt(ss_res / len(y)), "r2_vs_mean": (1 - ss_res / ss_tot) if ss_tot else None}


def loo(X, y):
    """Leave-one-out RMSE: refit without each row and predict it."""
    X = np.asarray(X, float); y = np.asarray(y, float); err = []
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        err.append(y[i] - X[i] @ lsq(X[m], y[m]))
    return math.sqrt(float(np.mean(np.square(err))))


o2t_fit = [r for r in recs if r["direction"] == "odor_to_taste" and r["use"] == "fit"]
t2o_fit = [r for r in recs if r["direction"] == "taste_to_odor" and r["use"] == "fit"]
checks = [r for r in recs if r["use"] == "direction"]
holdout = [r for r in recs if r["use"] == "holdout"]
# The 11 direction checks of the first version tune lam; checks added later are held out.
FIRST_CHECKS = {"stevenson_caramel_sweet", "stevenson_caramel_sour", "stevenson_strawberry_sweet",
                "stevenson_maltol_sweet", "labbe_vanilla_sweet", "labbe_cocoa_bitter", "nasri_sardine_salty",
                "gao_methional_salty", "gao_dmts_salty", "green_vanillin_sour", "green_citral_salty"}
# Later checks that were seen before a model choice and guided it, so they no longer
# test the model: Labbe's cocoa bitterness and Loi's cocoa checks (only borrowed sweetness
# and bitterness suppress), Alfaro's lemon sourness (a smell's own main lift wins over its
# borrowed sweetness) and Pfeiffer's acid on strawberry (acid lifts fruity smells).
# The clean checks are the later ones minus these.
GUIDED_CHOICES = {"loi_cocoa_bitter", "loi_cocoa_sour", "alfaro_lemon_sour", "pfeiffer_acid_strawberry",
                  "marsh_acid_banana", "hudson_miracle_strawberry",
                  # the salt misses that led to holding back only shown tastes
                  "manabe_methylbutanol_salty", "batenburg_sotolon_salty", "xiaoham_heptanal_salty",
                  "xiaoham_3methylbutanal_salty", "xiaoham_benzaldehyde_salty", "xiaoham_octanal_salty"}


def fit_model(lam, version="new"):
    """Fit (g, a, h) for one suppression scale. version 'old' is the first model:
    no suppression, no general lift, symmetric taste to smell through C."""
    if version == "old":
        Xg = [[o2t_terms(r, 0.0, C)[0]] for r in o2t_fit]
        Hm = C.copy()
    else:
        Xg = [[o2t_terms(r, lam)[0]] for r in o2t_fit]
        # Green et al. 2012: congruence is necessary but not sufficient, and its strength
        # did not predict the size of the lift. So a taste lifts every smell it is paired
        # with (positive PMI) by the same amount, not in proportion to PMI.
        Hm = (C > 0) * GATE * H_REL
    yg = [r["observed"] for r in o2t_fit]
    bg = lsq(Xg, yg)
    # MSG gets its own strength when taste_to_smell.csv says so: one more column,
    # fitted only on the MSG effects.
    Hu = np.zeros_like(Hm)
    if version != "old" and UMAMI_OWN:
        ku = TASTES.index("umami")
        Hu[:, ku] = Hm[:, ku]; Hm = Hm.copy(); Hm[:, ku] = 0.0
    Xh = [[t2o_term(r, Hm), t2o_term(r, Hu)] for r in t2o_fit]
    yh = [r["observed"] for r in t2o_fit]
    bh = lsq(Xh, yh)
    m = {"lam": lam, "g": float(bg[0]), "h": float(bh[0]), "h_umami": float(bh[1]) if UMAMI_OWN else float(bh[0]),
         "Hm": Hm, "H": Hm * bh[0] + Hu * bh[1], "version": version}
    m["fit_g"] = {**stats(yg, np.asarray(Xg) @ bg), "n": len(yg), "loo_rmse": loo(Xg, yg)}
    m["fit_h"] = {**stats(yh, np.asarray(Xh) @ bh), "n": len(yh), "loo_rmse": loo(Xh, yh)}
    return m


def predict(m, r):
    if r["direction"] == "odor_to_taste":
        if m["version"] == "old":
            return m["g"] * o2t_terms(r, 0.0, C)[0]
        return m["g"] * o2t_terms(r, m["lam"])[0]
    return t2o_term(r, m["H"])


def sign_ok(m, r):
    pr = predict(m, r)
    return bool(np.sign(pr) == (1 if r["observed"] == "+" else -1)) and abs(pr) > 1e-9


def score(m, ids=None):
    rs = [r for r in checks if ids is None or r["id"] in ids]
    return sum(sign_ok(m, r) for r in rs), len(rs)


old = fit_model(0.0, "old")
new = fit_model(LAM)
later = {r["id"] for r in checks} - FIRST_CHECKS
clean = later - GUIDED_CHOICES
log(f"old model: g = {old['g']:.3f} (RMSE {old['fit_g']['rmse']:.3f}, LOO {old['fit_g']['loo_rmse']:.3f}), "
    f"h = {old['h']:.1f} (RMSE {old['fit_h']['rmse']:.3f}, LOO {old['fit_h']['loo_rmse']:.3f}); "
    f"checks first {score(old, FIRST_CHECKS)}, later {score(old, later)}")
log(f"new model: lam = {LAM}, g = {new['g']:.3f} (RMSE {new['fit_g']['rmse']:.3f}, "
    f"LOO {new['fit_g']['loo_rmse']:.3f}), h_sweet = {new['h']:.1f} (RMSE {new['fit_h']['rmse']:.3f}, "
    f"LOO {new['fit_h']['loo_rmse']:.3f}); checks first {score(new, FIRST_CHECKS)}, later {score(new, later)}")
log(f"clean checks (later, guided no choice): new {score(new, clean)}, old {score(old, clean)}")
for l in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
    mm = fit_model(l)
    log(f"   lam {l}: g {mm['g']:.2f} RMSE {mm['fit_g']['rmse']:.3f} first {score(mm, FIRST_CHECKS)} later {score(mm, later)}")
for r in holdout:
    log(f"holdout {r['id']}: observed {r['observed']}, old {predict(old, r):.2f}, new {predict(new, r):.2f}")

g_val, h_val = new["g"], new["h"]
H = new["H"]                                 # 15 x 5, taste to smell
E = o2t_matrix(LAM)                          # 15 x 5, smell to taste per unit g (signed)
n_ok, n_checks = score(new)
gains = {"g": {"value": g_val, **new["fit_g"]},
         "h": {"value": h_val, **new["fit_h"]}, "lam": {"value": LAM}}

with open(os.path.join(OUT, "fit_report.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "use", "direction", "odor", "target", "observed_rel_change", "predicted_old", "predicted_new",
                "sign_ok_old", "sign_ok_new", "check_set", "source", "note"])
    for r in recs:
        obs = r["observed"] if isinstance(r["observed"], str) else round(r["observed"], 3)
        so = sn = cs = ""
        if r["use"] == "direction":
            so, sn = sign_ok(old, r), sign_ok(new, r)
            cs = ("first version" if r["id"] in FIRST_CHECKS else
                  "guided a choice" if r["id"] in GUIDED_CHOICES else "clean")
        r["predicted"] = predict(new, r); r["predicted_old"] = predict(old, r)
        if r["use"] == "direction":
            r["sign_ok"] = sn; r["sign_ok_old"] = so; r["check_set"] = cs
        w.writerow([r["id"], r["use"], r["direction"], r["odor"], r["target"], obs, round(r["predicted_old"], 3),
                    round(r["predicted"], 3), so, sn, cs, r["source"], r["note"]])
fit_rows = {"odor_to_taste": o2t_fit, "taste_to_odor": t2o_fit}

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
    "lam": LAM,
    "K": K.tolist(),
    "E": [[round(float(x), 5) for x in r] for r in E],
    "H": [[round(float(x), 5) for x in r] for r in H],
    "L": round(L_ODOR, 4),
    "fit": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in gains.items()},
    "fit_rows": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                  if k not in ("s0", "t0", "dt", "p", "k")}
                 for r in fit_rows["odor_to_taste"] + fit_rows["taste_to_odor"] + holdout + checks],
    "foods": [{"id": fd["id"], "label": fd["label"], "recipes": pair_strength[i],
               "s": [round(float(x), 3) for x in S[i]], "t": [round(float(x), 3) for x in T[i]]}
              for i, fd in enumerate(kept)],
    "meta": {"recipes_used": len(recipes), "foods": len(kept), "odor_threshold_cv_r2": round(float(cv_r2), 3),
             "odor_thresholds_measured": int(len(Y)), "links_measured": n_measured, "links_imputed": n_imputed,
             "moderate_odor_level": round(L_ODOR, 3), "c0_ppm": C0_PPM, "direction_checks_ok": n_ok,
             "direction_checks": len(checks), "direction_checks_ok_old": score(old)[0],
             "first_checks": score(new, FIRST_CHECKS), "later_checks": score(new, later),
             "first_checks_old": score(old, FIRST_CHECKS), "later_checks_old": score(old, later),
             "clean_checks": score(new, clean), "clean_checks_old": score(old, clean),
             "old": {"g": round(old["g"], 4), "h": round(old["h"], 3), "g_rmse": round(old["fit_g"]["rmse"], 4),
                     "g_loo": round(old["fit_g"]["loo_rmse"], 4), "h_rmse": round(old["fit_h"]["rmse"], 4),
                     "h_loo": round(old["fit_h"]["loo_rmse"], 4)}},
}
with open(os.path.join(OUT, "model.json"), "w") as f:
    json.dump(model, f, separators=(",", ":"))
log("wrote", OUT)
