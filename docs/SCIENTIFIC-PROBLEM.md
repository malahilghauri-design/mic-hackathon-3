# Scientific problem (Gap A)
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


Structures analysed: atom columns, vacancies, lattice spacing. Target user: a microscopy researcher who needs measurements she can defend, plus an explicit cannot-conclude / unreliable warning when imaging conditions shift.
Not claimed: real-material identification, chemistry, defect physics, or performance on real STEM.
