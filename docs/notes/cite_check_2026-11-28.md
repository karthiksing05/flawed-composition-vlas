# Citation check, body of paper/icml2027/main.tex (before \appendix), 2026-11-28

Scope: 38 keys cited in the body. All 38 exist on the web with matching title, authors and year. Metadata was checked against arXiv abs pages (and proceedings pages where noted). Abstracts were read; Table 1 of CRAFT and Table 2 of MESA were read for the numbers.
Edited: paper/icml2027/references.bib and refs_extra.bib only. main.tex untouched.

NOTE: build.sh regenerates references.bib with `grep -v '^  note = ' ../refs.bib > references.bib; cat refs_extra.bib >> references.bib`. Two consequences. (1) Entries that live in ../refs.bib (taxpose2211, libero2306, pi0_2410, pi05_2504, xvla2510, dehaan1905 [dehaan is in refs_extra], liberocf2602, foci2609, grant2603) need the same fixes in ../refs.bib, or the next build reverts them. (2) The build strips `note = ` lines from the ../refs.bib part, so the new CoRL/NeurIPS notes on liberocf2602, foci2609 and grant2603 vanish unless moved to refs_extra.bib or kept as howpublished. mesa2611 and peek2509 are in refs_extra.bib (and I appended them to references.bib too).

| key | verified | fix made | sentence accuracy |
|---|---|---|---|
| mesa2611 | Y | full title, 9 authors, CoRL 2026 note; marker removed | PROBLEM (S1) |
| peek2509 | Y | title, 9 authors, now @inproceedings ICRA 2026 (pages not listed); marker removed | partly (S2) |
| craft2610 | Y | none | numbers OK (Table 1: 8.4/84.2, 2.8/64.3, 1.1); related-work sentence has no \cite (S3) |
| liberopro2510 | Y | none | OK |
| liberocf2602 | Y | note: CoRL 2026 Spotlight | OK |
| liberoplus2510 | Y | none | PROBLEM (S4) |
| emukpere2602 | Y | none | OK |
| actvla2607 | Y | none | OK |
| acvla2607 | Y | none | OK |
| reguide2609 | Y | none | OK (training-free wrapper, rebinding, several backbones) |
| lilovla2602 | Y | none | partly (S2) |
| harnessvla2607 | Y | none | OK (frozen VLA) |
| vpvla2603 | Y | none | PROBLEM (S2) |
| w2vla2606 | Y | none | PROBLEM (S2) |
| taxpose2211 | Y | CoRL 2022 proceedings = PMLR 205:1783-1792, year 2023 | OK |
| spot2411 | Y | none (arXiv only) | OK |
| foci2609 | Y | note: CoRL 2026 | OK |
| oawam2605 | Y | none | OK |
| potvla2607 | Y | none | OK |
| jiang2610 | Y | none | PROBLEM (S5) |
| grant2603 | Y | note: NeurIPS 2026 poster | OK (activation injection/patching) |
| wang2607 | Y | none | PROBLEM (S6) |
| jiangaudit2606 | Y | none | minor (S7) |
| wulff2610 | Y | none | OK (activation/attribution patching) |
| schmalz2026 | Y | none (workshop poster, NeurIPS 2026 RoboPAD) | OK (hedged: favours previously paired places, only for untrained word combinations) |
| gerigk2610 | Y | none | OK |
| cofact2608 | Y | none | OK |
| better2604 | Y | none | OK (abstract names three failure modes; "taxonomy" is a mild stretch) |
| robocombine2610 | Y | none | OK (start-state gap at handoffs) |
| libero2306 | Y | @inproceedings, NeurIPS 36, Datasets and Benchmarks Track, 2023 (pages not confirmed, omitted) | OK |
| pi0_2410 | Y | @inproceedings RSS 2025, doi 10.15607/RSS.2025.XXI.010 (was 2024 misc) | OK |
| pi05_2504 | Y | @inproceedings CoRL 2025, PMLR 305:17-40 | OK |
| gr00tn1_2503 | Y | none (arXiv only, no venue) | OK |
| xvla2510 | Y | @inproceedings ICLR 2026 | OK |
| smolvla2506 | Y | none (arXiv only) | OK |
| dehaan1905 | Y | added volume 32 (pages not confirmed; one source gave 11666-11677, so left out) | OK |
| geirhos2020 | Y | none (NMI 2(11):665-673 confirmed) | OK |
| wen2020 | Y | none (NeurIPS 33; pages not confirmed) | OK |

## Sentences that misstate a source (main.tex NOT edited)

S1. Related work, benchmarks: "MESA reports composite-task drops for four models and gives no breakdown of failure kinds."
Problem: MESA Table 2 gives composite drops for six single-arm baselines (DP, PG-FM, GR00T-N1.6, pi0, pi0-FAST, pi0.5) and seven bimanual ones (plus PG-Bin), not four. The no-breakdown claim is right (only a caveat that failures may mix grounding and execution).
Rewrite: "MESA reports composite-task drops for six single-arm and seven bimanual baselines (pi0.5: 62.8 to 46.7 on single-arm) and gives no breakdown of failure kinds."

S2. "Other fixes edit a frozen policy or add a where-module: PEEK, LiLo-VLA, Harness VLA, VP-VLA and w^2VLA."
Problem: only Harness VLA (frozen VLA) and ReGuide-style wrappers fit "frozen". PEEK overlays VLM-predicted paths and masks on observations (policies are trained on them). LiLo-VLA is a modular reaching plus object-centric interaction pipeline. VP-VLA trains a controller with an auxiliary grounding loss. w^2VLA is a new trained architecture that splits declarative from procedural knowledge.
Rewrite: "Other fixes add a planner, a where-module or a modular interface around the policy (PEEK, LiLo-VLA, Harness VLA, VP-VLA) or restructure the action model (w^2VLA)."

S3. "CRAFT reports 8.4%, 2.8% and 1.1% success ... (its Table 1)" has no \cite. Numbers are correct (FT-full on Pick-Place, undemonstrated combinations). Rewrite: "\citet{craft2610} report ..." (craft2610 is cited only in the intro).

S4. "LIBERO-PRO, LIBERO-CF and LIBERO-Plus show collapse under perturbed objects and instructions."
Problem: LIBERO-Plus finds collapse under camera, robot initial state and layout changes and finds models largely insensitive to language perturbations (they ignore instructions). Collapse under instruction perturbation is not what it reports.
Rewrite: "LIBERO-PRO and LIBERO-Plus show collapse under perturbed objects, layouts and initial states, and LIBERO-PRO, LIBERO-CF and LIBERO-Plus show that models ignore or override the instruction."

S5. "ReGuide and Jiang et al. state the division between local skill and global grounding."
Problem: ReGuide's title and abstract (correct WHERE, preserve HOW) support it. Jiang et al.'s abstract frames a gap between encoding the target (linear probes recover it) and grounding it; it does not discuss local skill.
Rewrite: "ReGuide separates where from how, and Jiang et al. show that the instructed target is encoded but does not control the action."

S6. "A partner-count law of Wang et al. did not reproduce" (related work pointer and Section 3, line ~209).
Problem: the abstract and page of 2607.29687 contain no partner-count law. They say a structured subset of instruction combinations that covers action-relevant dependencies suffices, and that sparse-training failure is instruction steering. If the law is in the body of the paper, cite the section; the abstract alone does not support it. I could not read the full text. Suggested rewrite if unsupported: "A coverage rule from \citet{wang2607} (a structured subset that covers action-relevant dependencies suffices) ..." Please check against the PDF.

S7. "the LIBERO shortcut audit \citep{jiangaudit2606}": the paper audits five benchmarks (LIBERO, CALVIN, SimplerEnv, RoboCasa, RoboTwin 2.0) with four diagnostics; LIBERO is the headline (a 0.09B no-language probe matches state of the art). Suggest "the benchmark audit of \citet{jiangaudit2606}, whose LIBERO result is a language-free probe at state of the art".

Also: schmalz2026 matches the NeurIPS page (hedged "favour"); the sentence says "trace wrong destinations ... to places the object was paired with before", slightly stronger than "favour by 10-11 points above uniform, and only for unseen word combinations". Consider "find wrong destinations biased toward places the object was paired with before".

## Source URLs
- MESA https://arxiv.org/abs/2611.05567 (CoRL 2026 per comments; Table 2 read via https://arxiv.org/html/2611.05567)
- PEEK https://arxiv.org/abs/2509.18282 ; ICRA 2026 https://research.nvidia.com/labs/srl/publication/li-2026-peek/
- CRAFT https://arxiv.org/abs/2610.00524 (Table 1 via /html/)
- LIBERO-PRO https://arxiv.org/abs/2510.03827 ; LIBERO-CF https://arxiv.org/abs/2602.17659 ; LIBERO-Plus https://arxiv.org/abs/2510.13626
- Emukpere https://arxiv.org/abs/2602.24143 ; ACT-VLA https://arxiv.org/abs/2607.00351 ; AC-VLA https://arxiv.org/abs/2607.15714 ; ReGuide https://arxiv.org/abs/2609.38616
- LiLo-VLA https://arxiv.org/abs/2602.21531 ; Harness VLA https://arxiv.org/abs/2607.08448 ; VP-VLA https://arxiv.org/abs/2603.22003 ; w2VLA https://arxiv.org/abs/2606.21496
- TAX-Pose https://proceedings.mlr.press/v205/pan23a.html ; SPOT https://arxiv.org/abs/2411.00965 ; FOCI https://arxiv.org/abs/2609.08743 ; OA-WAM https://arxiv.org/abs/2605.06481 ; POT-VLA https://arxiv.org/abs/2607.18016
- Jiang https://arxiv.org/abs/2610.06235 ; Grant https://arxiv.org/abs/2603.19233 ; Wang https://arxiv.org/abs/2607.29687 ; Jiang audit https://arxiv.org/abs/2606.04233 ; Wulff https://arxiv.org/abs/2610.10178
- Schmalz https://neurips.cc/virtual/2026/162908 ; Gerigk https://arxiv.org/abs/2610.10912 ; CofactVLA https://arxiv.org/abs/2608.04396 ; BeTTER https://arxiv.org/abs/2604.18000 ; RoboCombine https://arxiv.org/abs/2610.15425
- LIBERO https://papers.nips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html ; pi0 https://roboticsproceedings.org/rss21/p010.html ; pi0.5 https://proceedings.mlr.press/v305/black25a.html
- GR00T N1 https://arxiv.org/abs/2503.14734 ; X-VLA https://proceedings.iclr.cc/paper_files/paper/2026/hash/630d293833e09e1ecd892a898a20b074-Abstract-Conference.html ; SmolVLA https://arxiv.org/abs/2506.01844
- de Haan https://papers.nips.cc/paper/9343-causal-confusion-in-imitation-learning ; Geirhos https://doi.org/10.1038/s42256-020-00257-z ; Wen https://proceedings.neurips.cc/paper/2020/hash/1b113258af3968aaf3969ca67e744ff8-Abstract.html

## Six UNVERIFIED-CITE entries (checked 2026-12-01)

Checked against PMLR pages, arXiv abstract pages and a NeurIPS search result. Fixes are in `paper/icml2027/refs_extra.bib`, keys unchanged, markers removed.

- cliport2109: year 2021 -> 2022 and PMLR v164, pp. 894-906 (CoRL 2021 proceedings, 5th CoRL). Title and authors were correct.
- transporter2010: PMLR v155, pp. 726-747, year 2021 (2020 CoRL proceedings). Authors and title were correct.
- vima2210: title is "VIMA: Robot Manipulation with Multimodal Prompts" (the arXiv v1 title had "General"). ICML 2023, PMLR v202, pp. 14975-15022. Authors were correct.
- bahdanau2019: title, authors and ICLR 2019 were correct. No change apart from removing the marker.
- nmn2016: title, authors and CVPR 2016 were correct. Added pp. 39-48 from memory (the CVF page returned 403). Treat the pages as unconfirmed.
- oreo2021: title, authors and NeurIPS 2021 were correct. Added volume 34 and arXiv 2110.14118. Proceedings pages were not confirmed, so none are given.

main.tex sentence checks (main.tex not edited):
1. Line 84, CLIPort and Transporter Networks "give the architecture separate pathways for what and where". This is accurate for CLIPort (semantic and spatial streams). Transporter has attention and transport modules, not a what/where split. Suggested rewrite: "CLIPort \citep{cliport2109} gives the architecture separate semantic and spatial pathways, and Transporter Networks \citep{transporter2010} predict where to pick and place from spatial feature displacements; these are the closest precedent ..."
2. Line 84, "Neural module networks \citep{nmn2016} and the study of \citet{bahdanau2019} ask when modular networks generalize systematically and whether training alone finds the modular solution". This holds for bahdanau2019 only. NMN introduces modules assembled per question and does not study systematic generalization. Suggested rewrite: "Neural module networks \citep{nmn2016} compose reusable modules per question, and \citet{bahdanau2019} ask when such modular networks generalize systematically and whether training alone finds the modular solution."
3. Line 80, "VIMA \citep{vima2210} defines systematic-generalization levels for novel object-target combinations". VIMA's four-level protocol covers placement, combinatorial, novel-object and novel-task generalization, so "novel object-target combinations" is only part of it. Suggested rewrite: "VIMA \citep{vima2210} defines a four-level protocol for systematic generalization, from placement changes to novel tasks."
4. Line 88, "Object-aware regularization \citep{oreo2021} targets it directly". This matches the source: OREO masks semantic objects to reduce causal confusion. No change.
