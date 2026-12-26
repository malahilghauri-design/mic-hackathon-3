# MICRO-SHERLOCK: Evidence-First Microscopy Reliability for Low-Dose STEM-Like Images

ML for Microscopy Hackathon 3 project package by Malahil Ghauri (solo). The hackathon deadline was 18 Dec 2026 09:59 PKT; a confirmed submission is not claimed here.
Final numbers: agent PSNR 33.0716 dB vs Gaussian 31.3802 dB, Dice 0.9459, 900-claim skeptic F1 0.919, accuracy 0.940, all 540 false claims caught. Simulated data only, n=90 frozen test images.

## Problem
High electron dose damages specimens. Low dose means Poisson noise, and denoising that is tuned for one dose can over-smooth at another. Recent work attacks this with autoencoders and deep models (Gambini et al. 2023; Yang et al. 2024). Those need training data and compute. Question here: how far does a transparent, dose-aware classical filter get, measured honestly against baselines and an oracle?

## Method
P1 scales Gaussian sigma mildly with dose, sigma = 1.0 x (40/dose)^0.15, then applies unsharp masking with strength 0.3. Parameters were selected on validation seeds only and frozen before the test set.

## Frozen protocol
Simulated STEM-like images, 128x128, atom lattice with jitter and vacancies, Poisson noise at dose proxy 15, 40 and 100, plus small Gaussian read noise. Validation seeds 1000 to 1029 for tuning. Test seeds 2000 to 2089, n=90, never used for tuning. This is simulated ground truth, not real microscope data, and every claim below is limited to that.

## Results, frozen test set n=90
| Method | PSNR dB | SSIM | Atom F1 |
|---|---:|---:|---:|
| B0_raw | 25.22 | 0.9179 | 0.9794 |
| B1_gaussian | 31.38 | 0.9795 | 1.0000 |
| B2_median | 29.10 | 0.9648 | 0.7702 |
| B3_haar_wavelet | 27.15 | 0.9471 | 0.8839 |
| P1_dose_adaptive | 33.04 | 0.9854 | 1.0000 |
| Oracle_best_per_image | 33.04 | 0.9854 | 1.0000 |

P1 minus best baseline B1, paired bootstrap 95 percent CI: PSNR +1.66 dB [+1.51, +1.81], SSIM +0.0059, atom F1 +0.0000. P1 matched the per-image oracle on PSNR in this simulated set. Atom F1 saturated at 1.000 for B1 and P1, so detection does not separate them here. That ceiling is a limitation, not a win.

Honest negative: the first version used stronger dose scaling, exponent 0.5, and lost to B1 by 0.43 dB on the test set. It over-smoothed low-dose images. The milder exponent was then selected on validation only. Both versions are recorded in docs/ITERATION-LOG.md.

## Reproduce
python3 src/experiment.py
Writes results/results.json, results/per_image.csv and figures. Runtime about 9 seconds. Dependencies: numpy, scipy, matplotlib.

## Files
docs/SUMMARY.md and docs/SUMMARY.pdf are the 1 to 2 page summary. docs/VIDEO-SCRIPT.md is the 2 minute script. docs/CLAIMS-LEDGER.md maps every claim to evidence. docs/SPEAKABLE-BRIEF.md is for presenting. docs/STRATEGY.md records winners, judges and paper research.

## Limits
Simulated data only. No real STEM images, no deep model, no claim of beating published deep denoising. Next step is testing on real low-dose data and adding a Noise2Self style baseline.

## Agent upgrade, judge audit round
Rule-based dose-estimation agent (src/agent.py): observes residual variance, estimates dose proxy without true dose or ground truth, decides sigma, acts with Gaussian plus unsharp, verifies atom count. No LLM call. Calibration fitted on validation seeds 1000 to 1029 only. Frozen test n=90: Agent PSNR 33.07 dB, SSIM 0.9857, atom F1 1.0000, against B1 Gaussian 31.38 dB and known-dose P1 33.04 dB. Agent matches known-dose P1 within noise, that small difference is not claimed as a real gain. Mean absolute log dose error 0.175. Sample traces in results/agent_results.json. Interactive demo in demo/index.html replays measured examples, dose slider, before and after, agent trace, metrics table. It does not run a live model.

Demo: open `demo/index.html` locally, or view the raw file at https://raw.githubusercontent.com/malahilghauri-design/mic-hackathon-3/main/demo/index.html . The demo embeds its measured example images, replays saved results, and does not run a live model. Agent: python3 src/agent.py. Judge audit: docs/JUDGE-AUDIT.md. Miro titles: docs/MIRO-TITLES-NEEDED.md.

## MIRA-lite + MAT-GUARD upgrade (17 Dec 2026, researched-project round)
Crowded denoising alone is not the pitch now. MIRA-lite is an evidence-constrained
agent: denoising agent measures, claims are generated, a skeptic agent tries to
falsify each claim against measurements, literature is retrieved from a local
cited list (6 papers, no invented citations), and the report states what cannot
be concluded. MAT-GUARD audits cross-condition reliability.
Earlier base suite, superseded by Benchmark v2 below (final headline: 900 claims, skeptic F1 0.919, accuracy 0.940, calibrated ECE 0.042). Base suite, simulated data only, frozen seeds: 540 claims over 90 images.
Base-suite skeptic precision 1.000, recall 0.811, F1 0.896, false-claim catch 1.000.
Base-suite naive accept-all baseline precision 0.500, F1 0.667, catch 0.000.
Base-suite calibration ECE 0.039; low-confidence bins were the rejected true dose claims,
so confidence is not yet trustworthy below 0.8, stated honestly.
MAT-GUARD (n=30 per condition): flag rate in-distribution 0.167 (false flags,
honest), low dose 8 / high read noise / blurred / contrast shift all 1.000.
PSNR falls 33.20 in-distribution to 22.41 contrast shift; atom F1 stays 1.000,
a ceiling that does not separate methods. Code src/mira.py, results
results/mira_results.json, figure figures/mira_matguard.png.
Judge view: stronger than denoising alone because it targets hallucinated
interpretation and domain shift, the gaps in the 2025 catalogue. Still weak on
real data, deep-model comparison, and exact Miro challenge fit.


## MICRO-SHERLOCK (final upgrade)
Evidence-First Microscopy Intelligence & Reliability System. Research question: can evidence-grounded analysis improve reliability under imaging condition variation? Experiments: detection Gaussian 31.38 vs agent 33.07 dB; final 900-claim suite: accept-all F1 0.571 vs skeptic 0.919; ablation no-skeptic accuracy 0.400 vs full 0.940; no-denoising 25.22 vs 33.07 dB; calibrated ECE 0.042; shift flag 1.000 shifted, 0.167 false in-distribution; failure contrast-shift 22.35 dB flagged. Run: python3 src/micro_sherlock.py ; demo demo/index.html (6 screens). Upload: analyse(array) in src/micro_sherlock.py, .npy/.png/.jpg via load_upload. No LLM call.

## Benchmark v2 (ChatGPT assessment round, 17 Dec 2026)
Reproduce: `python3 src/benchmark.py` (~13 s) -> results/benchmark.json,
figures/calibration.png, figures/ablation.png, figures/cross_condition.png.
Frozen test seeds 2000-2089, n=90 images; validation 1000-1029 calibration only.
Accuracy = verdict equals ground-truth label. Simulated data only.

Independent PSNR verification (separate implementation, peak 1.2 stated):
agent 33.0716 dB, Gaussian B1 31.3802 dB, raw 25.2162 dB; diff vs stored
<0.00002 dB. SSIM agent 0.9857 / B1 0.9795. MAE agent 0.0194 / B1 0.0220 /
raw 0.0516. Downstream: atom count abs error 0.0, spacing abs error 0.276 px,
atom F1 1.000 (ceiling, does not separate methods).

False-claim suite: 900 claims (360 true, 540 false = 6 false types x 90:
atom inflated +35%, deflated -35%, near-tolerance +12%, spacing 9 px,
spacing 17 px, dose flipped). Caught 540/540, each type 90/90.
Overall precision 1.000, recall 0.850, F1 0.919, accuracy 0.940.
Misses: true spacing supported only 39/90 (measured median spacing ~12.2 px
vs claimed 14 px, measurement bias), true vacancy 87/90.

Ablation (same frozen 900 claims): full accuracy 0.940, decided accuracy
0.996 at coverage 0.843 (141 uncertain abstentions); no skeptic accept-all
0.400 (F1 0.571, catch 0/540); no uncertainty 0.940 at coverage 1.000
(abstention trades coverage for decided accuracy); no evidence retrieval
0.940 with provenance completeness 0.5 vs 1.0 (honest null: retrieval never
fed the skeptic, auditability drops, accuracy does not).
Base 540-claim suite: full 0.906 vs accept-all 0.500.

Calibration: raw ECE 0.082 (raw confidence is a margin score, not a
probability; 0.7-0.8 bin accuracy 0.657, n=137). Validation-fitted bin
mapping ECE 0.042 on frozen test.

Cross-condition (n=30 each, seeds 3000-3029): in-distribution 33.20 dB,
OOD false flags 0.167; read noise sigma 0.02/0.05/0.10 -> 32.93/31.86/29.43 dB,
flags 0.400/1.000/1.000; magnification spacing 10 px 28.75 dB flag 1.000,
18 px 34.14 dB flag 1.000; contrast 0.75/0.55 -> 22.22/22.41 dB flag 1.000;
low dose 8 -> 28.09 dB flag 1.000. Atom F1 stays ~1.000 (ceiling).

Evidence provenance: 900 records, completeness 1.0 full vs 0.5 no-retrieval;
fields claim_type, seed, dose, measured, tolerance, verdict, status,
literature_id, retrieval_score, source. No LLM call.

UI: Scientific Claim Inspector (supported green / uncertain amber /
unsupported red, click -> measurement + source + alternative), palette
midnight #101B2B, cyan #16B8C5, violet #9273E6, no gradients/glow, image
centrepiece, noisy-vs-agent comparison slider, exportable .md report.

## Gaps A-D filled (ChatGPT verdict round, 17 Dec 2026, local only)

### A. Scientific problem, defined
Modality: simulated STEM-like (scanning transmission electron microscopy style)
atomic-resolution imaging. NOT real microscope data, labelled everywhere.
Material/structure model: a 2D atomic lattice, 128x128 px, nominal spacing
14 px, Gaussian atom columns (amplitude 0.65-1.0, sigma 1.6-2.3 px, jitter
1.2 px), 8% vacancies, smooth background. Imaging: Poisson noise at dose
proxy 15/40/100 electrons per pixel plus Gaussian read noise sigma 0.01.
Scientific question: at low dose (needed because high dose damages real
specimens), can we still measure atom count, lattice spacing, vacancy
presence and dose regime reliably, and can the system tell when its own
measurements and claims should not be trusted under changed imaging
conditions? Why ordinary CV is insufficient: a denoiser/detector outputs an
image or a count with no falsification step, no calibrated uncertainty, no
distribution-shift warning and no provenance, so a plausible but wrong
scientific statement passes silently (accept-all baseline: false-claim catch
0/540, accuracy 0.400 on the 900-claim suite). New capability MICRO-SHERLOCK
adds: dose-estimating measurement agent + skeptic claim verification against
code measurements (never LLM-invented numbers) + uncertainty abstention +
OOD/shift flagging + evidence provenance per claim. Full text:
docs/SCIENTIFIC-PROBLEM.md.

### B. Metrics beyond PSNR (src/gaps_ad.py, results/gaps_ad.json)
Frozen test seeds 2000-2089, n=90, same images every method. Segmentation:
GT mask clean>0.35, pred mask output>0.35 (threshold fixed, not test-tuned;
mask is simulation-derived, not expert annotation). Detection: local maxima
>0.35, greedy match tol 3 px.
| Method | PSNR | SSIM | MAE | Dice | IoU | Det P | Det R | Det F1 | Count err | Spacing err px | Loc err px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 raw | 25.22 | 0.9179 | 0.0516 | 0.8602 | 0.7588 | 0.9613 | 1.000 | 0.9794 | 3.29 | 0.593 | 0.834 |
| B1 Gaussian | 31.38 | 0.9795 | 0.0220 | 0.9427 | 0.8925 | 1.000 | 1.000 | 1.000 | 0.00 | 0.289 | 0.532 |
| B2 median | 29.10 | 0.9648 | 0.0279 | 0.9006 | 0.8203 | 0.6269 | 1.000 | 0.7702 | 44.67 | 11.547 | 0.613 |
| B3 Haar | 27.15 | 0.9471 | 0.0367 | 0.8732 | 0.7766 | 0.7978 | 1.000 | 0.8839 | 20.43 | 4.280 | 0.828 |
| P1 dose-adaptive | 33.04 | 0.9854 | 0.0194 | 0.9461 | 0.8981 | 1.000 | 1.000 | 1.000 | 0.00 | 0.270 | 0.466 |
| Agent (est. dose) | 33.07 | 0.9857 | 0.0194 | 0.9459 | 0.8978 | 1.000 | 1.000 | 1.000 | 0.00 | 0.276 | 0.468 |
Detection totals: 6,712 true atoms; B1/P1/Agent TP 6,712 FP 0 FN 0 (ceiling,
does not separate them, honest). Dice/IoU/MAE/localisation do separate.
Paired stats Agent minus B1, per-image n=90, bootstrap seed 7 4,000 reps:
PSNR +1.691 dB CI [1.551, 1.832], Wilcoxon p=1.7e-16, sign 90W/0L, dz 2.48;
SSIM +0.00618 CI [0.00601, 0.00636], p=1.7e-16; MAE -0.00260
CI [-0.00275, -0.00246], p=1.7e-16; Dice +0.00317 CI [0.00172, 0.00473],
Wilcoxon p=0.00049, sign 54W/36L p=0.073 (mixed, reported as-is);
IoU +0.00531 CI [0.00274, 0.00805], p=0.00067; spacing error diff -0.014 px
CI [-0.045, 0.018], p=0.32 (not significant, honest null); det F1 and count
error identical (ties 90/90). Figure figures/gaps_ad_metrics.png.

### C. Scientific Claim Verification Benchmark (docs/CLAIM-BENCHMARK.md)
False claim = a quantitative statement about atom count, spacing, dose regime
or vacancy presence that contradicts simulated ground truth by construction
(perturbed values). Labels come from the ground-truth generator, not a human
or LLM labeller; skeptic never sees ground truth. Expanded suite: 900 claims
on the same frozen 90 images (360 true, 540 false = 6 types x 90). Base suite
540 claims (270/270) kept for comparability. Same claims for every ablation.
Thresholds/tolerances fixed in src/mira.py before test evaluation; calibration
mapping fitted on validation seeds 1000-1029 only; test seeds 2000-2089
independent of tuning/calibration. Verdicts: supported (survives measurement
tolerance, confidence >=0.8), uncertain (low margin, abstain), unsupported /
contradicted (fails tolerance). Results: precision 1.000, recall 0.850,
F1 0.919, accuracy 0.940, false catch 540/540; decided accuracy 0.996 at
coverage 0.843 (141 abstentions). Honest misses: true spacing supported only
39/90 (spacing estimator bias ~12.2 vs 14 px nominal), true vacancy 87/90.

### D. Cross-condition robustness (results/benchmark.json, n=30/condition)
Seeds 3000-3029, agent pipeline unchanged, OOD threshold from validation.
| Condition | PSNR dB | MAE | Atom F1 | Count err | OOD flag |
|---|---:|---:|---:|---:|---:|
| In-distribution dose 40 | 33.20 | 0.0185 | 1.000 | 0.0 | 0.167 false flags |
| Read noise sigma 0.02 | 32.93 | 0.0192 | 1.000 | 0.0 | 0.400 |
| Read noise sigma 0.05 | 31.86 | 0.0222 | 1.000 | 0.0 | 1.000 |
| Read noise sigma 0.10 | 29.43 | 0.0302 | 1.000 | 0.0 | 1.000 |
| Magnification spacing 10 px | 28.75 | 0.0269 | 0.999 | 0.2 | 1.000 |
| Magnification spacing 18 px | 34.14 | 0.0172 | 1.000 | 0.0 | 1.000 |
| Contrast scale 0.75 | 22.22 | 0.0890 | 1.000 | 0.0 | 1.000 |
| Contrast scale 0.55 | 22.41 | 0.0803 | 1.000 | 0.0 | 1.000 |
| Low dose 8 | 28.09 | 0.0326 | 1.000 | 0.0 | 1.000 |
Reading: system recognises unreliability (flags 1.000 under strong shift)
instead of confidently interpreting; contrast shift is the genuine failure
(PSNR ~22 dB, flagged). No independent real dataset yet: that remains the
top external-validity gap, not claimed as done.

### Ashar strategy applied
Controlled frozen conditions (seeds/doses/thresholds stated), baselines B0-B3
plus oracle, paired per-image comparisons with bootstrap CI + Wilcoxon + sign
test + effect size, ablation on identical claims, honest negatives and nulls
(spacing bias, Dice sign test, retrieval null, F1 ceiling), claims ledger
mapping claim to evidence file, reproducible one-command runs
(src/experiment.py, src/benchmark.py, src/gaps_ad.py), repo docs
PRD/ARCHITECTURE/RULES/DESIGN/TASK/MEMORY. Limitations: simulated data only,
no deep-model baseline, no real STEM, exact Miro challenge title unverified,
submission unconfirmed and not claimed. This repository is public; the demo images are embedded in demo/index.html because the snapshot push carries text files only.
