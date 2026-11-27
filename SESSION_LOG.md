# Session log

## 2026-11-27: start/stop scripts
- `Start.command` / `Stop.command`: double-click in Finder (macOS); tested through `open` (Terminal), first run built `.venv`.
- `./start.sh`, `./stop.sh` and `./app.sh start|stop|status|restart` (background server, `.run/` pid/port/log,
  first start creates `.venv` if no Python has the requirements). Checked: start, already-running, custom port,
  port held by another program (refuses, never stops it), stopping a server started outside the script, fresh `.venv`.

## 2026-11-27: project created and first full build
- Scaffolded from the shared analysis-toolkit template (registry -> CLI / web / static demo / tests).
- Built 23 tools in 6 areas: Image basics (power_spectrum, bandpass, denoise, pixel_calibration, lattice_filter),
  CTF (ctf_simulate, ctf_estimate, ctf_astig, ctf_correct), Movies (motion_correct, motion_patch, dose_weight),
  Single particle (pick_template, pick_dog, extract, class2d, fsc, project), Tomography (tomo_reconstruct,
  missing_wedge, tilt_align), Morphometry (particle_size, organelle_morph). 15 routine, 8 advanced.
- Methods in `core_*.py`, synthetic data in `synth_*.py` (sphere-built ring complex with analytic projections,
  pseudo-atom map, weak-phase CTF micrographs with Poisson noise, lattices, negative stain, organelles, drifting and
  rotating movies with radiation damage, tilt series with per-tilt shifts).
- Added an MRC reader/writer and a `halves` input kind; an in-browser CTF lab page; Thon-ring background and icon;
  6 workflows; 58 glossary terms. Removed the template example tool.
- Decisions: CTF sign convention = RELION/CTFFIND (positive underfocus, CTF negative at low k). Tomography uses a
  sparse pixel-driven projector so WBP, SIRT and the simulation share one geometry. SIRT in the tool uses
  non-negativity (unconstrained SIRT got worse with iterations on the noisy demo). Fiducial-alignment errors are
  reported after removing the x-shift component that only translates the volume.
- Measured validation (demos): Thon minima 0.33% from true zeros; pixel size 0.017% error; defocus +17 A at 1.8 um;
  astigmatism +11 / -0.4 A, 0.3 deg; motion trajectory 0.13 px RMS; local motion correlation 0.34 -> 0.44; dose
  weighting 8-3 A correlation 0.058 -> 0.084; DoG picking F1 0.98, template F1 0.81; class2d ARI 0.89 at SNR 0.1
  (0.65 at 0.05, 0.97 at 0.2); FSC 0.143 = 4.10 A vs true 4.07 A; WBP 0.70 / SIRT 0.75 correlation; missing-wedge
  elongation 1.66 vs 1.55 theory at +-60 deg; tilt alignment 0.43 / 0.22 px; particle sizes -4.4%; membrane FWHM
  6.74 vs 7.0 nm.
- Problems found and fixed: patch alignment tapered patches before mean subtraction (fixed-pattern bias towards zero
  shift); bead tracking lost beads on NaN comparisons (rewritten with mutual nearest neighbours + model-based
  re-detection); a spurious low-frequency Thon minimum (depth threshold raised); class2d rotated particles the wrong way after
  the polar search (blurred averages, seen in the screenshot review; fixed, ARI 0.77 -> 0.89 at SNR 0.1).
- Next: soft assignment for class2d, MRC header pixel size, tilt-axis fitting (see ROADMAP).
