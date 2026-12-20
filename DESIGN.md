# Design: Dose-Adaptive Denoising for Low-Dose STEM-Like Images

## Principles
Pretty, animated, aesthetic, professional and attractive, never gaudy or overloaded. Figma-quality UI where a UI exists, hand-drawn animated illustrations and Gen Z colours for user-facing apps.

## Current design
See README, demo folder and figures in this repository. Figures must show measured results with readable labels.

## Accessibility
Readable text, clear contrast, public links only after approval, video text readable at submission size.

## Project note
Agent PSNR 33.07 dB vs Gaussian 31.38 dB, test n=90, simulated STEM-like data labelled. Deadline 18 Dec 2026 09:59 PKT, not submitted, Miro exact challenge title unverified.

Demo shows dose slider, before/after, evidence chain, skeptic verdict and MAT-GUARD flag. Pretty, professional, not gaudy.


## MICRO-SHERLOCK
Scientific workstation, deep navy, cyan/violet, Inter, 6 screens, animated, not chatbot.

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

## Alpenglow-style instrument redesign (17 Dec 2026)
Demo rebuilt as premium scientific instrument: top bar, left dataset/navigation panel with dose thumbnails and sample metadata, large central microscopy canvas with noisy/agent compare slider, scale bar and bottom toolbar, right channels/intensity histogram/reliability panel. Palette midnight #101B2B, cyan #16B8C5, violet #9273E6; amber uncertainty, red invalid/contradictory, green verified/supported only. No gradients or glow; image is centrepiece. Claim Inspector verdicts: Supported / Contradictory / Inconclusive. All 6 sections, measured numbers, simulated label and report export retained.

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
public repo/video/submission still hers. Local only, nothing pushed.

## VisionSeg-style workstation redesign (17 Dec 2026, local only)
Demo rebuilt same style as user screenshot: left Image Gallery (dose 15/40/100) + Image Scale (px only, simulated, no invented µm) + segmentation info + workspace nav; central large microscopy canvas with contour ellipse overlays and grain IDs, noisy inset, scale bar; Analysis Results table below (Object ID, Area, Length, Width, Perimeter, Elongation, ECD) from measured segmentation of seed 2000 sample (76 objects per dose, mask denoised >0.35, demo/assets/objects.json); right Contour Visualization (thickness/color/opacity/style, Show Grain IDs), Grain ID Customization, Output Units, measurement type ECD/Feret, statistical report / recalculate / save / Export COCO / Generate Plots buttons, reliability panel. Row/contour click highlights both ways, delete/reset, contour controls live, exports download real CSV/COCO/MD. Claim Inspector, 6 sections, measured numbers, gaps A-D and simulated label retained. Nothing pushed.

Colour correction 17 Dec 2026: black background, teal-green #19E3D2 / cyan #16B8C5 contours and headings, purple #7C3AED / violet #9273E6 / magenta accents, colourful teal-centre purple-halo microscopy centre image on black, matching user reference images.
