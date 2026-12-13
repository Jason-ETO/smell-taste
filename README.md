# Smell and taste explainer

An explainer of how smell and taste change each other. It is not a predictor and not research grade.

Each food gets a taste vector `t` over the 5 basic tastes and a smell vector `s` over 15 smell families. A pairing matrix `C` (15 x 5), learned from recipes, says which smells and tastes belong together. Each sense then pushes on the other:

```
t' = t + g * E^T s,  E = (C*G) - suppression    (a smell lends the tastes it usually comes with,
                                                and those borrowed tastes hold back other tastes)
s' = s + H t,  H = h * [C > 0] * gate    (a taste lifts only the smells it pairs with, and only where studies show it;
                                          acid at half strength)
```

`K` (5 x 5) says how strongly one taste suppresses another in a mixture, read from Keast and Breslin 2003. Only borrowed sweetness and bitterness suppress, because only sweet- and bitter-smelling odors have been shown to lower another taste. A smell family's borrowed taste holds back only tastes that family goes with less, so a smell's own main lift wins (lemon's citrus smell raises sourness instead of its borrowed sweetness holding sourness back). `G` lets only citrus smells lend sourness. In `H`, sugar lifts every smell it pairs with by the same amount, salt and MSG lift only meaty smells, acid lifts only fruity smells, and bitter lifts none. There is still no masking within a sense: a food's own sugar does not soften its own sourness. The gains `g` and `h` are fitted to published effect sizes.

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
| `data/curated/foods.csv` | 167 foods, with recipe names, FlavorDB entity, USDA food number, curated free glutamate and organic acid, and where each amount came from |
| `data/curated/descriptor_map.csv` | Keywords that sort FlavorDB odor descriptors into 15 smell families |
| `data/curated/taste_compounds.csv` | Taste detection thresholds and relative sweetness |
| `data/curated/effect_sizes.csv` | The 148 published effects used to fit and check the model, with sources |
| `data/curated/taste_suppression.csv` | The taste on taste suppression matrix `K`, with its source |
| `data/curated/borrowed_taste_suppression.csv` | Which borrowed tastes may suppress (sweet and bitter), with the odor studies behind each |
| `data/curated/taste_to_smell.csv` | Which tastes lift which smells, with the evidence |
| `data/out/food_vectors.csv` | Smell and taste vectors for the 147 foods kept |
| `data/out/congruence_C.csv` | The pairing matrix (positive PMI) |
| `data/out/congruence_signed_pmi.csv` | The signed PMI, for reference |
| `data/out/fit_report.csv` | Every effect with its observed value and the first and current model's predictions |
| `data/out/model.json` | Everything the page needs |
| `web/template.html`, `web/index.html` | The page, before and after the model is embedded |
| `web/i18n.json` | All page text in English (`en`) and Simplified Chinese (`zh`), by key. The page has an English / 中文 switch; the comment at the top of the script in `web/template.html` explains how to add a string |

## Data sources

| Source | Used for | Licence |
|---|---|---|
| FlavorDB, Garg et al. 2018, Nucleic Acids Research 46:D1210. Used through the GitHub repackaging LamborLoki/flavordb-molecules, because the FlavorDB site cannot be reached from the build machine | Aroma molecules per food, odor descriptors, bitter flags | CC BY-NC-SA 3.0, so non commercial use only |
| Ahn et al. 2011, Flavor network and the principles of food pairing, Scientific Reports 1:196, via Pepton21/flavor-network | 56,498 recipes (56,209 used) | Research data |
| Abraham et al. 2012, odor detection thresholds, via the Pyrfume data archive | Potency of 155 measured molecules, and the training set for imputation | See Pyrfume |
| USDA National Nutrient Database, SR28, via alyssaq/usda-sqlite | Sugars, sodium, caffeine, theobromine, total glutamic acid | Public domain |
| Umami Information Center, Umami in Foods white paper (Table 1), and umamiinfo.com food pages | Free glutamate for 41 foods | Free to read |
| Low et al. 2017, PLoS One 12:e0188784 | Detection thresholds for salt, citric acid, MSG and caffeine | CC BY |

## How each piece is built

**Smell vector.** Every FlavorDB molecule in a food counts once. Its weight is `log2(1 + C0 * potency) * specificity`, where:

- potency is 1 / odor detection threshold, measured where Abraham 2012 has it and otherwise imputed by ridge regression on 13 structure features (cross validated R2 0.47)
- `C0` = 0.01 ppm, one nominal concentration for every molecule, since FlavorDB only lists presence
- specificity is `log(number of foods / number of foods listing the molecule)`, like IDF in text search

The weight is split equally across the smell families that the molecule's descriptors match. The whole smell scale is then set so the 99th percentile food scores 10.

**Taste vector.** Each taste is `log2(1 + taste activity value)`, where the activity value is concentration divided by detection threshold:

- sweet: sugars from USDA, with relative sweetness (fructose 1.2, glucose 0.65, maltose 0.4, lactose 0.3), against a sucrose threshold of 0.34 percent. USDA lists only total sugars for many foods (orange, fig, beet, pumpkin), and the first version read those as not sweet at all. Now, when the listed sugars add up to less than 80 percent of total sugars, total sugars count as sucrose
- salty: sodium from USDA as NaCl, threshold 0.02 percent
- sour: curated organic acid, threshold 0.015 percent as citric acid
- umami: curated free glutamate, threshold 0.012 percent as MSG. The `glutamate_source` column says where each value came from: 33 match the Umami Information Center white paper, 8 match or come from umamiinfo.com, and 20 are approximate. Where no curated value exists, 0.5 percent of USDA total glutamic acid is taken as free
- bitter: caffeine (threshold 0.007 percent) and theobromine (0.021 percent) from USDA, plus 0.25 threshold units for each BitterDB flagged molecule, scaled by its specificity

**Pairing matrix.** For each recipe, the smell vectors of its foods are summed, and so are the taste vectors. `M` is the sum over recipes of the outer product of the two. `C` is the positive part of the pointwise mutual information of `M`, so a cell is above zero only when that smell family and that taste meet more often than chance.

**Suppression.** Smell family `f` lends taste `j` by `(C*G)[f][j]`. Each taste `k` then loses `K[k][j] * (C*G)[f][j]` for every other taste `j` that family `f` goes with more than with `k` (so citrus, which goes with sourness more than sweetness, does not have its sourness held back), with `K` at face value (strong 0.5, moderate 0.25, weak 0.1, from Keast and Breslin 2003, Food Quality and Preference 14:111). So a caramel smell lends sweetness, and that sweetness holds sourness back. Borrowed sourness, saltiness and umami hold nothing back (their columns of `K` are set to 0), since no odor study shows them doing so. This choice was made after the two cocoa checks failed, because cocoa borrows umami from its roasted smell, so those two checks no longer test it. The scale of `K` was not tuned: values from 0.5 to 1.5 times give the same or nearly the same direction checks.

**Gains.** Both gains are least squares fits through the origin on relative effect sizes:

- `g`: observed relative taste change against `(E^T s)_k / t_k`, where `s` is the added aroma and `t` the base taste
- `h`: observed relative aroma change against `([C > 0]*gate dt) . p / L`, where `dt` is the added taste, `p` the unit direction of the aroma, and `L` = 7.16 a moderate smell level (the median food smell vector length). `h` is the sugar gain; salt and MSG are given the same gain on meaty smells and acid on fruity smells, because the studies give only the direction. A taste lifts every smell it pairs with by the same amount, not in proportion to the pairing strength: Green et al. 2012 concluded that pairing is necessary but not sufficient, and in their data the strength of the pairing did not predict the size of the lift (citral, a weak sweet pairing, was lifted as much as vanillin). Scaling by pairing strength gave LOO error 0.97; equal lifts give 0.71. Roasted and sulfurous smells are left out of salt's and MSG's reach, because Linscott tested broth aromas, Green found salt did nothing for vanillin (which FlavorDB tags as roasted), and Wise and Ledyard 2022 found MSG did nothing for onion aroma. The onion result was a held-out effect when this choice was made, so it no longer tests it

## What was fitted, and from which studies

Fit before and after, on the same effects (error is RMSE in relative change; LOO is the error when each effect is left out of the fit and predicted):

| | First version | Current |
|---|---|---|
| g, smell to taste (9 effects) | 3.24, RMSE 0.15, LOO 0.21 | 3.32, RMSE 0.16, LOO 0.21 |
| h, taste to smell (9 effects) | 51.2, RMSE 0.78, LOO 0.87 | 1.44, RMSE 0.59, LOO 0.71, R2 0.37 |
| Direction checks, none fitted | 66 of 90 | 66 of 90 |
| Of those, clean checks: added after the first version and used for no model choice | 54 of 73 | 53 of 73 |
| Of those, measured decreases | 2 of 23 | 7 of 23 |
| Held out: vanilla custard, sugar raised vanilla flavour 7.9 times | predicted +156 percent | predicted +259 percent |
| Held out: 3 watermelon odors in fructose raised sweetness 17 to 33 percent (Dai 2025) | error 0.11 | error 0.10 |
| Held out: onion aroma and vanillin on all five tastes, 2 rises and 8 nulls (Wise and Ledyard 2022) | error 0.21 | error 0.18 |
| Held out: MSG on onion aroma, no effect (Wise and Ledyard 2022) | predicted +290 percent | predicted 0 (used to set the gate) |
| Held out: honey aroma raised the sweetness of honey 24 percent (Mulheron 2024) | predicted +14 percent | predicted +15 percent |
| All 27 held-out smell to taste effects | error 0.168 | error 0.141 |
| Held-out taste to smell sizes that guided no choice: sugar on onion, sugar on vanilla milk, caffeine and citric acid on coffee (Lim 2014), MSG on chicken soup (Nishimura 2016), sweetness blocked in four foods (Hudson 2018), sugar and acid on tomato juice's green aroma (Ogino 2024) | error 0.61 | error 0.40 |
| Held out, added last: MSG raised chicken soup aroma 2.5-fold (Nishimura 2016) | predicted +330 percent | predicted +25 percent |
| Held out, added last: sugar raised vanilla flavour in vanilla milk 33 percent (Wang 2018) | predicted +39 percent | predicted +64 percent |
| Held out, added last: blocking sweetness lowered flavour 25 to 54 percent in strawberry, tomato, peanut and chocolate (Hudson 2018) | error 0.20 | error 0.16 |

Both columns use the current foods and data, so only the model differs. The first version's h is on a different scale (it multiplies pairing strengths of about 0.02), so compare the errors, not the gains. The Green 2012 rows now use the paper's own levels (0.56 M sucrose, 0.32 M NaCl, 10 mM citric acid) instead of assumed ones. The model still underpredicts the cherry drink, whose smell is spread over many families. The taste to smell fit rests on 5 nonzero effects from one study and is fragile.

Smell to taste (`g`):

- Bertelsen et al. 2020, Foods 9(2), PMID 32112074. Vanilla aroma in 2.5, 5 and 7.5 percent sucrose raised sweetness by 67, 3 and 13 percent.
- Wang et al. 2019, as summarised in Spence 2022, Food Quality and Preference. Pomegranate aroma raised sweetness by 10.9 percent. We assumed 5 percent sugar.
- Batenburg and van der Velden 2011, Journal of Food Science. Beef aroma raised saltiness by about 4.5 percent. We assumed 0.8 percent salt.
- Seo et al. 2013, Human Brain Mapping 34(1):62-76. Against odorless air, bacon odor raised saltiness by 14 percent and sweetness by 11 percent, and strawberry odor raised both by about 5 percent. The model underpredicts bacon on sweetness, since it pairs bacon with no sweetness.

Taste to smell (`h`), all from Green, Nachtigal, Hammond and Lim 2012, Chemical Senses 37:77, doi 10.1093/chemse/bjr068:

- 0.56 M sucrose (19.2 percent) doubled rated aroma of citral and vanillin, and tripled furaneol.
- In a cherry drink, doubling sugar raised aroma by 175 percent (4.8 to 9.6 percent sucrose) and then by 86 percent (9.6 to 19.2 percent).
- Salt and citric acid had no effect on citral or vanillin aroma. These four zero rows are in the fit, and the current model gets them exactly, because salt lifts only meaty smells and acid lifts none.
- Held out, not fitted: sucrose in vanilla custard raised vanilla flavour about 10-fold (0.95 log units), from below barely detectable. Both versions underpredict it.

Direction checks, not fitted (66 of 90 right in both versions). The 11 from the first version:

- Right now and before: caramel and strawberry aroma raise sweetness (Stevenson, Prescott and Boakes 1999, Chemical Senses 24:627); vanilla raises sweetness (Labbe et al. 2006, Food Quality and Preference); fish aroma raises saltiness (Nasri et al. 2011); methional and dimethyl trisulfide raise saltiness (Gao et al. 2022, Foods 11(15):2260).
- Fixed by suppression: caramel lowers sourness (Stevenson 1999); citral lowers saltiness (Green 2012).
- Broken: vanillin raises sourness (Green 2012), because vanilla no longer lends sourness. Cocoa raises bitterness (Labbe 2006) broke when suppression came in and was fixed again once borrowed umami stopped suppressing.
- Still wrong: maltol lowers sweetness (Stevenson 1999). Stevenson's subjects found maltol tasted bitter itself.

Added in this version, 11 checks:

- Stevenson et al. 1999: maracuja and lychee raise sweetness (right); damascone (rose-like) and angelica oil (herbal) lower sweetness (both wrong, because recipes pair floral and herbal smells with sweet foods).
- Isogai and Wise 2016, Chemical Senses 41:557: a sweet-smelling aroma raised sweetness and lowered bitterness, and a bitter-smelling aroma raised bitterness and lowered sweetness (all 4 right; the odors are not named in the abstract, so we used caramel and roasted).
- Linscott 2015 (Oregon State University MS thesis) and Linscott and Lim 2016, Food Quality and Preference 48:1: 0.18 M NaCl and MSG each raised retronasal chicken and soy sauce aroma (all 4 right).

Added after that, 28 more checks and 16 held-out sizes:

- Gao, Wang, Zhang, Chen, Wang and Sun 2022, Foods 11(15):2260, doi 10.3390/foods11152260: in 0.3 percent NaCl, three more Douchi odorants raised saltiness (2-ethyl-3,5-dimethylpyrazine, 2,5-dimethylpyrazine, 3-(methylthio)propanol; all right), and 2,6-dimethylpyrazine at its highest level lowered it (wrong: the model has no way for a savory smell to lower saltiness).
- Dai et al. 2025, Foods 14(6):1034, doi 10.3390/foods14061034: six watermelon juice odorants raised the sweetness of 2.5 percent fructose, which we took as 3 percent sucrose. For three the paper gives the size (2,4-hexadienal +1.67, ethyl propionate +1.08, ethyl acetate +0.83 points over a reference score of 5), so those are held out and their size predicted: +21, +9 and +20 percent against +33, +22 and +17 measured, an error of 0.10, close to the in-sample error of 0.16. The other three (octanal, 2-octenal, geranyl acetone) are direction checks (all right).
- Green et al. 2012: furaneol raised the sweetness of sucrose (right).
- Djordjevic, Zatorre and Jones-Gotman 2004, Experimental Brain Research 159:405: strawberry odor raised sweetness and soy sauce odor raised saltiness; Chokumnoyporn et al. 2015, International Journal of Food Science and Technology 50:2215: soy sauce odor made 20 mM NaCl saltier (all 3 right).
- Wise and Ledyard 2022, Chemosensory Perception 15(2):70-86, all held out: an onion thiol (300 ppb, standing in as the sulfurous family, since FlavorDB lacks it) raised the savory taste of 18 mM MSG by 76 percent (predicted +44) and changed no other taste; vanillin raised the sweetness of 200 mM sucrose by 55 percent (predicted +10, a clear underprediction at this high sugar level) and changed no other taste (predicted -16 percent for sourness, from borrowed sweetness); MSG and sucrose did not change onion aroma.
- Mulheron, DuBois and Mayhew 2024, Journal of Food Science: honey aroma (nose open against a nose clip) made 100 g/L honey 23 to 43 percent sweeter across four honeys, and plain sugar 5 percent sweeter. Held out as +24 percent (the mean less the sugar control); predicted +15.
- Loi, McClure, Hayes and Hopfer 2025, Food Quality and Preference 132:105584: smelling 100 percent chocolate while eating it raised its bitterness (right) and sourness (wrong, because cocoa's borrowed sweetness holds sourness back; right in the first version).
- Hort and Hollowood 2004 and Davidson et al. 1999, both as summarised in Spence 2021, Foods 10(7):1570: sweetness raised banana (isoamyl acetate) and mint flavour (both right).
- Pfeiffer, Hort, Hollowood and Taylor 2006, Perception and Psychophysics 68:216: in a strawberry drink, 10 percent sucrose raised rated strawberry flavour, defined as its smell dimension (right), and so did 0.3 percent acid, without changing aroma release (wrong at first, because only sugar, salt and MSG lifted smells). Green 2012 and Lim 2014 found citric acid did not lift citral, vanillin or coffee aroma, none of them fruity, so acid now lifts fruity smells only, with the same gain as sugar (assumed). Right now; this check guided that choice, so it no longer counts as a test.
- Kohri, Kira, Myojin, Kawanishi and Tomotake 2020, Journal of Nutritional Science and Vitaminology 66:325: hot-water extracts of basil, rosemary, parsley, anise or oregano made 0.4 percent saline 13 to 22 percent saltier, with no difference between herbs. Counted once, with the herbal family standing in. Wrong in both versions: recipes do not pair herbal smells with salt, so the first version predicts no change and the current one a small drop from borrowed sweetness. Since the herbs did not differ, the lift may come from the extracts' own taste rather than their smell.
- Manabe, Sakaue and Obata 2020, Journal of Food Science 85:2523: 3-methyl-1-butanol, a soy sauce odorant, raised saltiness (wrong now, right in the first version, because its borrowed sweetness holds saltiness back). We tried letting borrowed sweetness hold back only sourness and bitterness, the two with odor evidence. That fixed this check but broke citral lowering saltiness (Green 2012), left the score unchanged and the fit about the same (LOO 0.210 against 0.213), so the model was left as it was.
- Alfaro, Crowder, Sarma, Arthur and Pepino 2021, Chemical Senses 46:bjab026: without a nose clip, sucrose with strawberry extract tasted sweeter and coffee more bitter (both right), and citric acid with lemon extract more sour (wrong at first, because lemon's smell borrowed more sweetness than sourness, and the borrowed sweetness held sourness back). A smell family's borrowed taste now holds back only tastes the family goes with less, so citrus no longer holds back its own sourness. Right now; this check guided that rule, so it no longer counts as a test. The rule changed no other check.
- Shan, Pu, Cao, Shi, Li, Xiong, Li, Sun and Zhang 2024, Food Chemistry: X 22:101339: six yeast extract odorants raised the saltiness of 5 g/L NaCl: 2-methylpyrazine, 2,6-dimethylpyrazine, 2-methyl-3-furanthiol, furfuryl mercaptan, thiazole and 4-methylpentanoic acid (all 6 right in both versions). Here 2,6-dimethylpyrazine raised saltiness, while Gao 2022 found it lowered saltiness at its highest level.

Added last, after every model choice above, as a fresh test (24 of 40 right now and 25 of 40 in the first version, plus twenty-three held-out sizes):

- King, Duineveld, Arents, Meyners, Schroff and Soekhai 2007, Food Quality and Preference 18:286: raising sugar from 8 to 12 Brix in apple and orange drinks raised fruity aroma (right) and lowered green aroma (wrong: sugar has no way to lower a smell).
- Arvisenet et al. 2018, Food Quality and Preference: in model wines, raising sugar from 5 to 80 g/L raised fruity aroma (right).
- Veldhuizen, Siddique, Rosenthal and Marks 2018, Chemical Senses 43:17: sucrose and citric acid each raised the citrus rating of lemon extract (both right), and lemon extract lowered the sourness of citric acid (wrong in both versions), though it made plain sucrose taste sour.
- Gous, Almli, Coetzee and de Kock 2019, Nutrients 11:464: in a grapefruit-like drink, more grapefruit aroma lowered bitterness (right now, wrong in the first version); more sugar lowered grapefruit flavour (wrong in both: sugar can only lift a smell); more naringin raised grapefruit flavour (right in the first version, wrong now, since bitter lifts no smell).
- Wang, Hayes, Ziegler, Roberts and Hopfer 2018, Beverages 4:73: raising sugar from 1.31 to 3.82 percent in vanilla skim milk raised vanilla flavour 33 percent. Held out as a size. The current version predicts +64 percent and the first +39 percent. Sugar alone, with no vanilla, also raised the vanilla rating, so part of this may be sweetness read as vanilla.
- Frank and Byram 1988, Chemical Senses 13:445: strawberry odor raised the sweetness of sweetened whipped cream (right in both), while peanut butter odor did not raise sweetness and strawberry odor did not raise saltiness. Those two nulls are held out as sizes of zero: the current version predicts +6 and +1 percent, the first version +7 and +5 percent. Sugar and salt levels were assumed.
- Lim, Fujimaru and Linscott 2014, Food Quality and Preference 34:5: sucrose raised retronasal citral and coffee odor (both right in both versions), while caffeine and citric acid did not raise coffee odor. Those two nulls are held out as sizes of zero: the current version predicts 0 and +5 percent, the first version +24 and +82 percent. Taste levels were assumed.
- Tsitlakidou, Van Loey, Methven and Elmore 2019, Food Chemistry 284:125: raising sugar from 5.2 to 14.2 Brix in an orange drink raised overall orange flavour (right in both) and lowered a sharper citrus, non-orange note (wrong in both), though the least sweet drink was also the most bitter.
- Xiao et al. 2024, Food Chemistry: X 24:101853: trans-2-decenal, a green and fatty aldehyde from orange, lowered the sweetness of 5 percent sucrose, as did most of 11 similar compounds (wrong in both versions: the model links it to fruity and floral smells that pair with sweetness).
- Nishimura et al. 2016, Food Chemistry 196:577: adding up to 0.3 percent MSG to a model chicken soup raised its aroma up to 2.5-fold. Held out as a size. The current version predicts +25 percent and the first +330 percent, so MSG's lift on meaty aroma, which reuses sugar's strength, is probably too weak now.
- Linscott and Lim 2016, Food Quality and Preference 48:1, as summarised by Wise and Ledyard 2022: retronasal chicken and soy sauce aroma did not change the savoriness of MSG. Held out as sizes of zero. Both versions predict a rise (the current one +28 and +11 percent), though Wise found onion aroma raised savoriness 76 percent, so the evidence on smell lifting umami is mixed.
- Batenburg, Landrieu, van der Velden and Smit, Salt enhancement by aroma compounds (Expression of Multidisciplinary Flavour Science, pp. 51-54): cutting salt by 30 percent in beef bouillon lowered its beef and other aroma ratings, so salt lifts beef aroma (right in both versions). No test statistics were given, so it is a direction check only, and the salt levels were assumed. In the same paper, sotolon, a maple and caramel odorant, at 10 to 30 ppb raised the saltiness of chicken bouillon with 30 percent less salt (right in the first version, wrong now: its borrowed sweetness holds saltiness back a little).
- Hudson, Sims, Odabasi, Colquhoun, Snyder, Stamps, Dotson, Puentes and Bartoshuk 2018, Chemical Senses 43:481: a tea of Gymnema sylvestre, which blocks sweet taste, cut the sweetness of strawberry, tomato, peanut and chocolate, and their flavour fell 25, 26, 35 and 54 percent. Held out as four sizes, the only ones here where sugar goes down rather than up. The current version predicts drops of 42, 38, 14 and 42 percent (error 0.16), the first version 23, 25, 9 and 24 percent (error 0.20). We turned the sweetness ratings into sugar levels with an assumed power law, setting strawberry at 4 percent sugar, and matched chocolate to cocoa. Some of the drop may be lost sweetness read as lost flavour.
- Marsh, Friel, Gunson, Lund and MacRae 2006, Food Quality and Preference 17:376: in kiwifruit pulp, added sugar raised a banana-like fruity note (right in both versions), while added acids lowered that banana note (wrong in both: acid is set to lift fruity smells; this check led to halving acid's lift, so it no longer counts as a test) and raised a lemon-like note (right in the first version, wrong now, since acid lifts only fruity smells). Letting acid lift citrus smells too would undo Green's and Lim's finding that citric acid did not raise citral, a lemon odorant, so we left the setting as is. Sugar and acid levels were assumed.
- Hudson et al. 2018 again: miracle fruit, which makes acids taste sweet, made lemon, vinegar, strawberry and tomato much sweeter and less sour. Lemon and vinegar flavour fell, strawberry and tomato flavour rose. The current version gets strawberry and tomato right and lemon and vinegar wrong: it predicts lemon and vinegar flavour rising, because sugar lifts citrus smells while acid lifts only fruity ones. Strawberry came out as a slight drop until acid's lift was halved (see below), so it no longer counts as a test. The first version gets lemon and vinegar right by predicting that every flavour falls, strawberry by more than 100 percent. Sugar and acid levels were turned from ratings with assumed power laws.
- McBride and Johnson 1987, International Journal of Food Science and Technology 22:399: in a lemon juice drink, more sugar and more citric acid each raised overall flavour strength, acid more than sugar (both right in both versions, though the current version predicts a much smaller lift from acid, +5 percent against +78, since lemon's smell is mostly citrus). Overall flavour strength may include some of the taste itself.
- Bonnans and Noble 1993, Chemical Senses 18:273: in orange-flavoured solutions, more sweetener and more citric acid each raised fruitiness, acid more than sweetener (both right in both versions; the current version predicts +15 percent from acid and +19 from sugar, the first version +54 and +8). The authors could not tell a learned link from sweetness and sourness spilling into the fruit rating. The taste levels were assumed.
- Moldestad 2012, MS thesis, Washington State University: in a model apple juice, more sugar raised apple aroma and flavor (right in both versions). The abstract gives no sizes, and the sugar levels were assumed.
- Labbe, Damevin, Vaccher, Morgenegg and Martin 2006, Food Quality and Preference 17:582: vanilla aroma raised not only the sweetness but also the bitterness of an unfamiliar caffeinated milk drink, which the authors did not expect (right in the first version, wrong now: vanilla's borrowed sweetness holds bitterness back). The caffeine level was assumed.
- Stevenson, Prescott and Boakes 1999, read again for its nulls: lychee odor and angelica oil did not change the sourness of citric acid, and mango odor, acetoin (buttery) and eucalyptol did not change the sweetness of sucrose. Held out as sizes of zero: the current version predicts -4, -8, +18, +4 and +10 percent, the first version +36, +6, +18, +4 and +10 percent.
- Frank, van der Klaauw and Schifferstein 1993, Perception and Psychophysics 54:343: chocolate odor lowered the sourness of citric acid (7.3 to 4.8) and lemon odor lowered the bitterness of quinine (both right now, wrong in the first version), but only when people rated several qualities at once; rating one quality alone, the drops vanished or turned into rises. Most other checks here come from studies that asked for one quality, so these two favour the current version's suppression more than a like-for-like test would.
- de-la-Fuente-Blanco, Fernandez-Zurbano, Valentin, Ferreira and Saenz-Navajas 2017, Food Quality and Preference: in red wine made bitter with quinine, spicy, herbal (cis-3-hexenal), roasted and dried-fruit aromas did not change bitterness for novices, trained panellists or experts. Held out as four sizes of zero: the current version predicts +3, 0, +6 and -4 percent, the first version +8, 0, +5 and 0. An animal aroma (ethylphenols) raised bitterness for novices only, which we left out, since no smell family here is animal. The bitter level was converted to caffeine with an assumed ratio.
- Isaacs 2016, MS thesis, University of Tennessee: lemon and caramel odors raised the sweetness of 0.3 M sucrose (right in both versions), but in sweetened tea ginger odor lowered sweetness, and strawberry and blueberry odors lowered it in black tea (all three wrong in both versions, which predict rises of 15 to 21 percent). The model knows nothing of the tea itself, whose bitterness and own aroma may be what turned these smells against sweetness. The sugar level in the tea was assumed.
- Ogino 2024, Japanese Journal of Sensory Evaluation 28:89: adding salt to tomato juice lowered its green aroma, more with more salt, though the green odorants in the headspace did not change (wrong in both versions: salt can only lift meaty smells here). Added sugar and acid left the green aroma unchanged, held out as two sizes of zero, which both versions predict. Taste levels were assumed.
- Oladokun, Cook, Hort, James and Smart, ASBC Annual Meeting 2016: Hersbrucker hop oil raised the bitterness of a mildly bitter beer, and the rise went away with nose clips, so it came from smell (right in both versions, +5 percent now and +19 in the first). We took hop oil as the herbal family, and the bitter level was converted to caffeine with an assumed ratio.
- Syarifuddin, Septier, Salles and Thomas-Danguin 2022, Frontiers in Nutrition 9:873427: sardine aroma raised the saltiness of a semihard cheese with a third less salt (right in both versions). A butter aroma only tended to, and a blend of the two did nothing, which the authors did not expect. Sizes appear only in a figure.

Three of these fresh studies (King, Gous, Tsitlakidou) agree that more sugar lowers sharp green or citrus notes in fruit drinks, while Veldhuizen and Lim found sugar raised lemon and citral. The model can only let sugar lift a smell it pairs with, so it misses the drops; we left that as is rather than add a rule chosen after seeing these checks.

Most checks are increases, which the model gets right almost by default, since it links most smells to sweetness. The decreases are the real test: of 23 measured decreases, the current model gets 7 right and the first version 2 (both from miracle fruit, below). The price is 5 increases that the first version got right: chocolate's sourness (Loi 2025), 3-methyl-1-butanol's saltiness (Manabe 2020), sotolon's saltiness (Batenburg) and vanilla's bitterness in a milk drink (Labbe 2006), held back by borrowed sweetness, and vanillin's sourness (Green 2012), since vanilla no longer lends sourness. Herbs raising saltiness (Kohri 2020) is missed by both versions.

Which settings were chosen after seeing checks: only borrowed sweetness and bitterness suppress (after the cocoa checks, Labbe 2006 and Loi 2025); salt and MSG lift only meaty smells (after Wise's MSG on onion, a held-out size); a smell's own main lift wins (after Alfaro's lemon); acid lifts fruity smells (after Pfeiffer's acid), at half sugar's strength (after Marsh's acid lowering the banana note of kiwifruit and miracle fruit on strawberry; it also brought Lim's held-out citric acid on coffee from +10 to +5 percent, where no change was found). Kohri's and Manabe's misses were also in view when the lemon rule was chosen; it changed neither. Leaving out the checks that guided a choice and the 11 from the first version leaves 73 clean checks: the current version gets 53 and the first version 54. The suppression scale `lam` was fixed at 1 before any of these checks; 0.5 scores the same.

The two versions disagree on 18 direction checks: the current one alone gets 9 right (mostly decreases: Isogai's sweet and bitter odors, Gous's grapefruit aroma on bitterness, Stevenson's caramel on sourness, Green's citral on saltiness, Frank's chocolate on sourness and lemon on bitterness, plus miracle fruit on strawberry and tomato) and the first version alone gets 9 (Batenburg's sotolon on saltiness, Labbe's vanilla on the bitterness of a milk drink, Green's vanillin and Loi's chocolate on sourness, Manabe's soy sauce alcohol on saltiness, Gous's naringin on grapefruit aroma, Marsh's acid on the lemon note of kiwifruit, miracle fruit on lemon and vinegar). That split is no real difference (sign test p = 1). Where the current version is clearly better is the held-out sizes, above all the taste to smell ones, where the first version predicted large lifts that were not there.

Read but not used: Zhao et al. 2025 (Foods 14:3041) found that sulfur, pyrazine and limonene odorants raised MSG's umami, but the rise stayed when the nose was clipped, so it is not clearly a smell effect. Gao et al. 2022 also found two pyrazines with no effect on saltiness, but its forced-choice method gives no sizes. Hewson et al. 2008 (Food Quality and Preference 19:3) found that adding sugars and acids raised citrus flavour, but what we could read does not say which tastant did what. Nahon et al. 1998 (Chemical Senses 23:59) reported orange flavour rising with sucrose and maltitol mixtures, with numbers only behind a paywall. Suess, Brockhoff, Meyerhof and Hofmann 2018 (Journal of Agricultural and Food Chemistry 66:2301) found that (R)-citronellal cut the bitterness of caffeine by 32 percent, but it does so by blocking two bitter taste receptors, not through smell, which this model does not cover. Paravisini et al. 2019 (PLoS ONE 14:e0223280) found that seven bitter compounds changed coffee aroma notes differently, but had no aroma-alone control to size a change against. Belz et al. 2017 (Foods 6:66) found that more salt in bread lowered a cheesy and a rose-like note, but salt also slows the yeast and changes which aroma compounds form, so it is not a clean test of taste on smell. Fondberg, Lundstrom and Seubert 2021 (Chemical Senses 46:bjab003) found sucrose added only about 3 points on a 100-point scale to basil and orange flower odor, pooled across odors and with no test against zero. A grant report by Manabe (2016) found that dried bonito aroma raised umami, a direction the model already gets right. Gaudette, Delwiche and Pickering 2016 (Chemosensory Perception 9:1) found that vanilla and black tea odors did not lower the bitterness of catechin; the current version would predict a small drop for vanilla through its borrowed sweetness, but the paper's text gives no concentrations or ratings to test a size against.

## Substitutions and choices

- **FlavorDB came from a GitHub copy.** The FlavorDB site and the main data hosts (PubChem, Zenodo, Figshare) are blocked from the build machine, so the CSV repackaging was used.
- **Taste does not come from FlavorDB molecules.** FlavorDB lists no sugars, salt or MSG, and taste compounds sit in almost every plant, so presence alone cannot tell lemon from strawberry. Taste comes from USDA concentrations and curated values instead, as an activity value over threshold.
- **Specificity weighting was added to smell.** About 100 generic molecules appear in nearly every plant in FlavorDB. Without the IDF style weight, every food's smell looked the same.
- **Positive PMI, with suppression from taste mixing.** Signed PMI gave large, odd suppressions, such as strawberry and vanilla pushing umami down, and it still got the measured suppressions wrong (caramel pairs with sourness in recipes). Suppression now comes from borrowed tastes holding back other tastes, following Stevenson 1999's account that an odor acts like the taste it smells of.
- **Within-food pairs count.** A food's own smell lifts its own taste, both in `C` and on the page.
- **Foods with fewer than 8 FlavorDB molecules were dropped:** cream, ham, salmon, molasses, chili and tuna. Maple was dropped earlier for lack of a FlavorDB match.
- **Foods with a generic FlavorDB smell were dropped.** FlavorDB gives 14 foods the same short generic molecule list (scallion, cream cheese, mozzarella, feta, hazelnut, and among the new foods winter squash, Swiss cheese, chickpea, artichoke, cottage cheese, pistachio, kale, cashew and lentil). Their smell would say nothing about the food, so any food whose smell direction nearly matches 3 or more others is dropped.
- **42 foods were added**, the most used recipe ingredients that have both a FlavorDB entry and a USDA record, such as zucchini, leek, clam, scallop, squid, blackcurrant, mandarin, fig and passion fruit. 28 were kept after the two rules above.
- **The page has an effect strength slider.** It scales both gains together, from 0 to 2 times the fitted values, because the fitted taste to smell gain makes large smell shifts.

## Weakest assumptions

1. Few measured effects back the gains, 9 for `g` and 9 for `h`, with 40 more held out to test them, and several had an assumed sugar or salt level. The taste to smell gain rests on one study (Green 2012): later searches found more studies where sugar or acid raised aroma (Pfeiffer 2006, King 2007, Arvisenet 2018, Veldhuizen 2018) but none with sizes we could read, so they are direction checks and `h` was not refitted. The one new size found, Wang 2018 on vanilla milk, was held out as a test instead of fitted: the current `h` overpredicts it about twofold, while it underpredicts Green's custard about threefold, so `h` is uncertain by roughly that much either way. Fitting Wang as well would barely move `h` (it still rounds to 1.4, LOO 0.66 against 0.71), because Green's larger effects dominate. Fitting both Wang and Nishimura's MSG on chicken soup gives `h` 1.5 and still predicts only +26 percent for the soup against 2.5-fold: one shared strength cannot cover sugar on vanilla milk (+33 percent) and MSG on chicken soup (+150 percent) at once, so MSG probably needs its own, larger strength once more sized studies exist.

   Five changes to the taste to smell term were tried and rejected:
   - MSG with its own strength. Setting the umami row's gain in `taste_to_smell.csv` to "fitted separately" fits it on the MSG effects alone. Fitted on Nishimura's soup, the only sized MSG effect, it comes out at 8.5, six times sugar's. Nothing is left to test it on, and on the page it would raise the meaty aroma of soy sauce with garlic from 2.6 to 49.9, which is not believable. The cause is the form, not the strength: the lift is added on top of a smell, so a strength big enough to lift a strong broth aroma 2.5-fold makes a weak meaty note grow nineteenfold. The option stays in the code, switched off.
   - A sugar lift that levels off. Raising the added sugar to a power below 1 fits Green's effects better (LOO 0.55 at 0.5, against 0.71) because her cherry drinks moved a lot for a small sugar change, but it makes the held-out vanilla milk worse (+135 percent predicted against +33). A power above 1 fits vanilla milk (+29 percent at 1.5) and fits Green worse (LOO 0.76). The studies disagree, so the power stays at 1.
   - Sugar lowering smells it rarely meets in recipes (negative pairing). At half strength it gets King's green aroma right, but it turns Lim's sugar on coffee aroma into a drop (wrong), predicts that sugar lowers onion aroma by 48 percent where Wise found no change, and fits Green worse (LOO 0.89). It does not fix the citrus drops either, because citrus pairs with sugar in recipes.
   - Taste scaling a smell instead of adding to it, s'_j = s_j (1 + (H t)_j), so a taste can only strengthen a smell that is there. This is more sensible on the page, where today the acid in soy sauce adds fruity aroma it does not have (soy sauce with garlic, fruity 1.0 to 5.3). But it fits Green worse (LOO 0.85 against 0.71), and it predicts the held-out sizes worse: vanilla custard +115 percent and chicken soup +9 percent, though vanilla milk improves to +17 percent against +33. So the lift stays added on top, and the soy sauce fruitiness is a known flaw.
   - Acid lifting citrus smells as well as fruity ones, after Marsh's lemon note. It gets Marsh's lemon and one more check right, but predicts that citric acid raises citral 51 percent where Green, whose effects set `h`, found no change, fits Green worse (LOO 0.713 against 0.706), and still gets miracle fruit on lemon wrong. Rejected.

   The held-out sweetness lifts are mostly underpredicted (vanilla custard, Wise's vanillin at 200 mM sucrose, honey). We tried making the smell to taste lift proportional to the taste level instead of added on top of it: it fit worse (LOO 0.218 against 0.213) and predicted the held-out sizes no better, because measured lifts do not grow with sugar level (Bertelsen's vanilla lift was largest at 2.5 percent). Dividing by the taste level to a power between 0 and 1 gave held-out errors of 0.161 to 0.165, no real gain, so the lift stays added on top. The likelier cause is odor strength: every odor is set to a moderate level, while Wise used a strong vanillin dose. Values come from abstracts, theses and summaries, and some percentages were computed by us from rating changes. Some studies did not name the odor, so we picked a smell family.
2. About 75 percent of molecule to food links (13,644 of 18,324) use an imputed odor threshold, and the imputation explains only about half the variance.
3. FlavorDB gives presence, not amount. One nominal concentration stands in for every molecule, and its value is arbitrary. No open, downloadable table of aroma molecule amounts per food was reachable from the build machine, so this is unchanged.
4. Organic acid amounts are approximate typical values, not checked against a table. USDA's FoodData Central, which lists organic acids for some foods, was not reachable from the build machine, and no open table covering these foods was found. Free glutamate now has a named source for 41 foods, but those are typical values, not measurements of one sample, and sources disagree (squid is 146 mg per 100 g in the white paper and 20 to 30 on umamiinfo.com). The theobromine threshold (3 times caffeine) and the BitterDB weight are assumptions.
5. The model is linear with no ceiling, and rating scale changes are treated as if they were in the model's log units.
6. Suppression strengths come from a qualitative review, not from measurements, and there is no masking within a sense. Salt and MSG are assumed to lift meaty aroma as strongly as sugar lifts the smells it pairs with, and acid to lift fruity aroma half as strongly; no study gives either size. Which taste a smell family goes with "more" is read from small differences in recipe pairing strength.
7. Smell families are coarse. Coffee's roasty sulfur compounds share a family with onion, so the model links coffee to umami.
8. Sourness pairs with many smell families in recipes, because vinegar, citrus and wine are everywhere. Only citrus smells are allowed to lend sourness, which is a judgement, not a fitted result.
9. About three quarters of the recipes are North American, so "familiar" means familiar to that cuisine.
10. Several rules were set from evidence that was also used to check the model (listed above, under which settings were chosen after seeing checks). Those checks no longer test the model, and the clean score leaves them out.
