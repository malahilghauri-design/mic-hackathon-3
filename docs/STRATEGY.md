# Strategy research, papers and winners first
Papers last 5 years: Gambini et al. 2023 low-dose STEM autoencoder with Poisson noise and benchmarking protocol. Yang et al. 2024 DIVAESR low-dose iDPC-STEM, PSNR and SSIM gains. Zhang et al. 2024 denoising before STEM recognition, Gaussian and NLM filters. Gap used here: transparent dose-aware classical baseline with frozen protocol, oracle and honest negatives, feasible solo in hours.
Winners taste: 2025 EM-Caddie won sponsor awards for no-code accessibility for microscopists. TwinSpec won 3000 dollars for a digital twin framework. JEOL prize went to Noise2Self denoising of real nano-XRD data. 2024 winners included domain translation, copilot and image-to-graph. Pattern: usable tool, real data or physics, clear demo. Our weakness against that taste: simulated data and no GUI. Strength: measured comparison, reproducibility, honest limits.
Judge and organiser: led by Prof. Sergei Kalinin, UT Knoxville. Themes include digital twins, AI agents, autonomous experiments, denoising and segmentation.
Distinctness: her previous projects are LLM evaluation, safety and agents. This is microscopy image analysis, distinct. Real problem: specimen damage at high dose. Marketing line: dose-aware denoising you can audit in 9 seconds.
Miro gap: exact Miro challenge titles were not readable through text fetch. She must open the Miro board and select the exact denoising or image analysis challenge in the submission form, otherwise prize eligibility is not guaranteed.

## Agent upgrade, judge audit round
Rule-based dose-estimation agent (src/agent.py): observes residual variance, estimates dose proxy without true dose or ground truth, decides sigma, acts with Gaussian plus unsharp, verifies atom count. No LLM call. Calibration fitted on validation seeds 1000 to 1029 only. Frozen test n=90: Agent PSNR 33.07 dB, SSIM 0.9857, atom F1 1.0000, against B1 Gaussian 31.38 dB and known-dose P1 33.04 dB. Agent matches known-dose P1 within noise, that small difference is not claimed as a real gain. Mean absolute log dose error 0.175. Sample traces in results/agent_results.json. Interactive demo in demo/index.html replays measured examples, dose slider, before and after, agent trace, metrics table. It does not run a live model.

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
