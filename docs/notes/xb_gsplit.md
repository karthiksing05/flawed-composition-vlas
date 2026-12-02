# XB G-class split and partner counts (EXPLORATORY, post hoc, NOT registered)

Script: experiments/xb_gsplit.py. Output: results/bench/xb/gsplit_exploratory.json. pi0fast excluded (excluded_models.json).

## Rule (fixed before reading any output)
Applied to every MESA/BiMESA episode that cls_mesa (xb_classes.py) labels G (instructed object never lifted 2 cm).
Candidates: the instructed object plus every non-receptacle object (category has no RKEYS word). d(t,j) = min over arms of eef-to-object distance.
Closest approach = argmin over (t, j).
- G-near: eef came within 5 cm of the instructed object (fumbled grasp).
- G-other: not G-near; the closest-approach object is not the instructed one and was within 5 cm.
- G-none: otherwise.
For held-out G-other only: whether the object reached was trained with the instructed receptacle (heldout_info partners_receptacle, substring match on category). Not available for partner cells.
Difference held-out minus partner: cell bootstrap, resampling cells within cell type, B=2000, default_rng(0).

## Table 1: counts among G (H held-out, P partner); share near / other / none
| Bench | Model | Type | Eps | G | near | other | none | Share |
|---|---|---|---|---|---|---|---|---|
| MESA | groot | H | 850 | 497 | 185 | 171 | 141 | .372/.344/.284 |
| MESA | groot | P | 2950 | 1402 | 656 | 390 | 356 | .468/.278/.254 |
| MESA | pi0 | H | 850 | 371 | 153 | 144 | 74 | .412/.388/.199 |
| MESA | pi0 | P | 2950 | 1078 | 543 | 291 | 244 | .504/.270/.226 |
| MESA | pi05 | H | 850 | 161 | 73 | 69 | 19 | .453/.429/.118 |
| MESA | pi05 | P | 2950 | 389 | 215 | 120 | 54 | .553/.308/.139 |
| BiMESA | groot | H | 400 | 139 | 1 | 22 | 116 | .007/.158/.835 |
| BiMESA | groot | P | 2700 | 678 | 17 | 111 | 550 | .025/.164/.811 |
| BiMESA | pi0 | H | 400 | 168 | 1 | 54 | 113 | .006/.321/.673 |
| BiMESA | pi0 | P | 2700 | 695 | 9 | 212 | 474 | .013/.305/.682 |
| BiMESA | pi05 | H | 400 | 63 | 0 | 16 | 47 | .000/.254/.746 |
| BiMESA | pi05 | P | 2700 | 276 | 9 | 47 | 220 | .033/.170/.797 |

## Table 2: held-out minus partner, G-other (95% cell-bootstrap CI)
| Bench | Model | share among G | rate per episode |
|---|---|---|---|
| MESA | groot | +.066 [-.045, .191] | +.069 [.004, .141] |
| MESA | pi0 | +.118 [-.022, .259] | +.071 [-.002, .163] |
| MESA | pi05 | +.120 [-.065, .301] | +.040 [.000, .083] |
| BiMESA | groot | -.005 [-.091, .085] | +.014 [-.021, .054] |
| BiMESA | pi0 | +.016 [-.105, .143] | +.056 [.012, .106] |
| BiMESA | pi05 | +.084 [-.068, .219] | +.023 [-.007, .056] |

G-near and G-none differences are in the JSON. Held-out G-other episodes whose reached object was trained with the instructed receptacle: MESA groot 76/171, pi0 49/144, pi05 24/69; BiMESA groot 1/22, pi0 11/54, pi05 2/16 (no chance baseline computed).

## Table 3: partner counts (median [min,max]) and mean E (read_main_fix1.json)
| Bench | H obj | H rec | H min(obj,rec) | P obj | P rec | mean E |
|---|---|---|---|---|---|---|
| MESA | 1 [1,2] | 5 [2,10] | 1 [1,2] | 2 [1,4] | 6 [2,10] | +.113 |
| BiMESA | 2 [1,3] | 6 [4,10] | 2 [1,3] | 2 [1,4] | 7 [1,10] | +.087 |
| RoboCasa | 4 [1,12] | 77 [23,77] | 4 [1,12] | 11.5 [2,13] | 59 [23,77] | -.062 |
| RoboTwin | 9 [4,16] | 9 [4,18] | 7 [4,12] | 13.5 [5,20] | 11 [4,19] | +.024 |

## Reading
On MESA the share of G episodes where the end effector went to a different object is higher on held-out than partner cells for all three models (+.07 to +.12), but every share interval includes zero; only the per-episode G-other rate for groot has a CI clearly above zero. On BiMESA the G-other share does not rise, and most G episodes are G-none (67-83%), with G-near near zero; hand-checked episodes show eef and object poses share a frame, so this likely reflects arms rarely reaching the object. The held-out episodes with a different object reached are a minority-to-third of G, and the trained-partner counts have no chance baseline. The mean E is highest where the median held-out minimum partner count is lowest (MESA, BiMESA), but with four benchmarks this is descriptive only. All of this is post hoc and not registered.

Spot checks (positions printed): MESA pi05 apple_plate_on ep0 eef 1.0 cm from the apple (near); BiMESA groot apple_plate_on ep29 closest approach 9.5 cm to the apple, 3.8 cm to a pomegranate (other); BiMESA groot open_and_mushroom... ep2 4.3 cm to the mushroom (near).
