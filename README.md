# Smell and taste explainer

An explainer of how smell and taste change each other. It is not a predictor and not research grade.

Each food gets a taste vector `t` over the 5 basic tastes and a smell vector `s` over 15 smell families. A pairing matrix `C` (15 x 5), learned from recipes, says which smells and tastes belong together. Each sense then pushes on the other:

```
t' = t + g * C^T s      (smell lifts the tastes it usually comes with)
s' = s + h * C t        (taste lifts the smells it usually comes with)
```

There is no masking within a sense, and both pushes only ever add. The gains `g` and `h` are fitted to published effect sizes.

The interactive page is published privately as "Smell and taste mixer" (https://claude.ai/artifact/Mda5uQVTnp1MxY8WbDGwun). A copy is in `web/index.html`.

## How to run

```
bash pipeline/fetch_data.sh              # clones the 4 data sources into data/raw (about 120 MB), pinned commits
python3 -I pipeline/build.py             # writes data/out/*
python3 -I pipeline/build_page.py        # embeds data/out/model.json and web/i18n.json into web/index.html
```

You need Python 3 with numpy. `build.py` also takes `[raw_dir] [out_dir]` if the raw data lives elsewhere.

## Files

| Path | What it holds |
|---|---|
| `pipeline/fetch_data.sh` | Downloads the raw data at fixed commits |
| `pipeline/build.py` | The whole model: vectors, pairing matrix, fit, outputs |
| `pipeline/build_page.py` | Builds the page from the template, the model and the page text |
| `data/curated/foods.csv` | 125 foods, with recipe names, FlavorDB entity, USDA food number, and curated free glutamate and organic acid |
| `data/curated/descriptor_map.csv` | Keywords that sort FlavorDB odor descriptors into 15 smell families |
| `data/curated/taste_compounds.csv` | Taste detection thresholds and relative sweetness |
| `data/curated/effect_sizes.csv` | The 25 published effects used to fit and check the model, with sources |
| `data/out/food_vectors.csv` | Smell and taste vectors for the 119 foods kept |
| `data/out/congruence_C.csv` | The pairing matrix (positive PMI) |
| `data/out/congruence_signed_pmi.csv` | The signed PMI, for reference |
| `data/out/fit_report.csv` | Every effect with its observed and predicted value |
| `data/out/model.json` | Everything the page needs |
| `web/template.html`, `web/index.html` | The page, before and after the model is embedded |
| `web/i18n.json` | All page text in English (`en`) and Simplified Chinese (`zh`), by key. The page has an English / 中文 switch; the comment at the top of the script in `web/template.html` explains how to add a string |

## Data sources

| Source | Used for | Licence |
|---|---|---|
| FlavorDB, Garg et al. 2018, Nucleic Acids Research 46:D1210. Used through the GitHub repackaging LamborLoki/flavordb-molecules, because the FlavorDB site cannot be reached from the build machine | Aroma molecules per food, odor descriptors, bitter flags | CC BY-NC-SA 3.0, so non commercial use only |
| Ahn et al. 2011, Flavor network and the principles of food pairing, Scientific Reports 1:196, via Pepton21/flavor-network | 56,498 recipes (56,192 used) | Research data |
| Abraham et al. 2012, odor detection thresholds, via the Pyrfume data archive | Potency of 155 measured molecules, and the training set for imputation | See Pyrfume |
| USDA National Nutrient Database, SR28, via alyssaq/usda-sqlite | Sugars, sodium, caffeine, theobromine, total glutamic acid | Public domain |
| Low et al. 2017, PLoS One 12:e0188784 | Detection thresholds for salt, citric acid, MSG and caffeine | CC BY |

## How each piece is built

**Smell vector.** Every FlavorDB molecule in a food counts once. Its weight is `log2(1 + C0 * potency) * specificity`, where:

- potency is 1 / odor detection threshold, measured where Abraham 2012 has it and otherwise imputed by ridge regression on 13 structure features (cross validated R2 0.47)
- `C0` = 0.01 ppm, one nominal concentration for every molecule, since FlavorDB only lists presence
- specificity is `log(number of foods / number of foods listing the molecule)`, like IDF in text search

The weight is split equally across the smell families that the molecule's descriptors match. The whole smell scale is then set so the 99th percentile food scores 10.

**Taste vector.** Each taste is `log2(1 + taste activity value)`, where the activity value is concentration divided by detection threshold:

- sweet: sugars from USDA, with relative sweetness (fructose 1.2, glucose 0.65, maltose 0.4, lactose 0.3), against a sucrose threshold of 0.34 percent
- salty: sodium from USDA as NaCl, threshold 0.02 percent
- sour: curated organic acid, threshold 0.015 percent as citric acid
- umami: curated free glutamate, threshold 0.012 percent as MSG. Where no curated value exists, 0.5 percent of USDA total glutamic acid is taken as free
- bitter: caffeine (threshold 0.007 percent) and theobromine (0.021 percent) from USDA, plus 0.25 threshold units for each BitterDB flagged molecule, scaled by its specificity

**Pairing matrix.** For each recipe, the smell vectors of its foods are summed, and so are the taste vectors. `M` is the sum over recipes of the outer product of the two. `C` is the positive part of the pointwise mutual information of `M`, so a cell is above zero only when that smell family and that taste meet more often than chance.

**Gains.** Both gains are least squares fits through the origin on relative effect sizes:

- `g`: observed relative taste change against `(C^T s)_k / t_k`, where `s` is the added aroma and `t` the base taste
- `h`: observed relative aroma change against `(C dt) . p / L`, where `dt` is the added taste, `p` the unit direction of the aroma, and `L` = 7.74 a moderate smell level (the median food smell vector length)

## What was fitted, and from which studies

| Gain | Value | Effects | RMSE | R2 against the mean |
|---|---|---|---|---|
| g, smell to taste | 3.85 | 5 | 0.21 | 0.24 |
| h, taste to smell | 64.1 | 9 | 0.82 | below 0 |

Smell to taste (`g`):

- Bertelsen et al. 2020, Foods 9(2), PMID 32112074. Vanilla aroma in 2.5, 5 and 7.5 percent sucrose raised sweetness by 67, 3 and 13 percent.
- Wang et al. 2019, as summarised in Spence 2022, Food Quality and Preference. Pomegranate aroma raised sweetness by 10.9 percent. We assumed 5 percent sugar.
- Batenburg and van der Velden 2011, Journal of Food Science. Beef aroma raised saltiness by about 4.5 percent. We assumed 0.8 percent salt.

Taste to smell (`h`), all from Green, Nachtigal, Hammond and Lim 2012, Chemical Senses 37:77, doi 10.1093/chemse/bjr068:

- 10 percent sucrose doubled rated aroma of citral and vanillin, and tripled furaneol.
- In a cherry drink, doubling sugar raised aroma by 175 percent (4.8 to 9.6 percent sucrose) and then by 86 percent (9.6 to 19.2 percent).
- Salt and citric acid had no effect on citral or vanillin aroma. These four zero rows are in the fit.

The `h` fit is poor. The model underpredicts the cherry drink, and it predicts that citric acid strengthens citral, because `C` pairs sourness with citrus smells, while Green found only sugar works.

Direction checks, not fitted (8 of 11 right):

- Right: caramel and strawberry aroma raise sweetness (Stevenson, Prescott and Boakes 1999, Chemical Senses 24:627); vanilla raises sweetness and cocoa raises bitterness (Labbe et al. 2006, Food Quality and Preference); fish aroma raises saltiness (Nasri et al. 2011, Food Quality and Preference); methional and dimethyl trisulfide raise saltiness (Gao et al. 2022, Foods 11(15):2260); vanillin raises sourness (Green 2012).
- Wrong: caramel lowers sourness and maltol lowers sweetness (Stevenson 1999); citral lowers saltiness (Green 2012). All three are suppressions, which positive PMI cannot produce.

## Substitutions and choices

- **FlavorDB came from a GitHub copy.** The FlavorDB site and the main data hosts (PubChem, Zenodo, Figshare) are blocked from the build machine, so the CSV repackaging was used.
- **Taste does not come from FlavorDB molecules.** FlavorDB lists no sugars, salt or MSG, and taste compounds sit in almost every plant, so presence alone cannot tell lemon from strawberry. Taste comes from USDA concentrations and curated values instead, as an activity value over threshold.
- **Specificity weighting was added to smell.** About 100 generic molecules appear in nearly every plant in FlavorDB. Without the IDF style weight, every food's smell looked the same.
- **Positive PMI instead of signed PMI.** Signed PMI gave large, odd suppressions, such as strawberry and vanilla pushing umami down. Positive PMI matches the agreed idea that familiar pairs shift more, and it has no suppression.
- **Within-food pairs count.** A food's own smell lifts its own taste, both in `C` and on the page.
- **Foods with fewer than 8 FlavorDB molecules were dropped:** cream, ham, salmon, molasses, chili and tuna. Maple was dropped earlier for lack of a FlavorDB match.
- **The page has an effect strength slider.** It scales both gains together, from 0 to 2 times the fitted values, because the fitted taste to smell gain makes large smell shifts.

## Weakest assumptions

1. Very few measured effects back the gains, 5 for `g` and 9 for `h`, and several had an assumed sugar or salt level. Values come from abstracts and summaries, and some percentages were computed by us from rating changes.
2. About 75 percent of molecule to food links (10,857 of 14,500) use an imputed odor threshold, and the imputation explains only about half the variance.
3. FlavorDB gives presence, not amount. One nominal concentration stands in for every molecule, and its value is arbitrary.
4. Free glutamate and organic acid amounts are approximate typical values compiled from memory of published tables, not measurements. The theobromine threshold (3 times caffeine) and the BitterDB weight are assumptions.
5. The model is linear with no ceiling, and rating scale changes are treated as if they were in the model's log units.
6. No suppression, so the model cannot show a smell making something taste less sour or less salty.
7. Smell families are coarse. Coffee's roasty sulfur compounds share a family with onion, so the model links coffee to umami.
8. Sourness pairs with many smell families in recipes, because vinegar, citrus and wine are everywhere, so most fruity, dairy and woody foods get a sour lift.
9. About three quarters of the recipes are North American, so "familiar" means familiar to that cuisine.
