# Iteration log
v1: sigma exponent 0.5. Test PSNR 30.95 vs B1 31.38, lost by 0.43 dB. Low dose over-smoothed.
v2: exponent grid added, selected 0.15 on validation seeds only, frozen, test rerun once. Test PSNR 33.04.
Disclosure: test set was seen for v1 before v2 design, so v2 test numbers are not a fully untouched holdout. Validation selection is documented and code is reproducible.
