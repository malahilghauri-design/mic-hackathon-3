# Scientific Claim Verification Benchmark (Gap C)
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


Claim types: true atom count / spacing 14 px / dose regime / vacancy present; false atom count +35%, -35%, near-tolerance +12%, spacing 9 px, spacing 17 px, dose flipped.
Reproduce: python3 src/benchmark.py (900 claims) and python3 src/mira.py (540 base).
