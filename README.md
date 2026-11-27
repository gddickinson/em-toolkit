# Electron Microscopy Toolkit

`emkit` is a Python toolkit, command line and local web app for transmission electron microscopy (TEM): negative
stain, cryo-EM single-particle analysis and electron tomography. It covers 23 methods, from power spectra and
pixel-size calibration through CTF estimation, movie motion correction, dose weighting, particle picking, 2-D
classification and FSC resolution to tilt-series alignment, tomogram reconstruction and organelle morphometry. Every
tool runs on synthetic data with a known answer and reports how close it gets, and every help page explains the
physics (contrast transfer, defocus, dose, the missing wedge) for readers who are new to EM.

![Home page](docs/img/home.png)

## Who it is for

- **Lab tasks:** screening negative-stain grids and sizing particles or vesicles; checking magnification; looking at
  Thon rings and estimating defocus; pre-processing cryo-EM movies; picking and classifying particles to judge sample
  heterogeneity; reporting a resolution; reconstructing and aligning tomograms; measuring organelles and membranes in
  thin sections. Also a teaching resource: the CTF lab page is a live simulator.
- **Job roles:** cryo-EM scientist, electron microscopy core specialist, structural biologist, image processing
  scientist, application scientist (EM vendors).

## Tools

| id | area | level | what it does |
|---|---|---|---|
| `power_spectrum` | Image basics | routine | Tile-averaged power spectrum, rotational average, Thon ring minima |
| `bandpass` | Image basics | routine | Gaussian / Butterworth low-, high- and band-pass filters set in Angstrom |
| `denoise` | Image basics | routine | Gaussian, Wiener (self-estimated spectrum) and non-local means denoising, compared |
| `pixel_calibration` | Image basics | routine | Pixel size (magnification) from a lattice reflection of known spacing |
| `lattice_filter` | Image basics | routine | Fourier peak filtering of 2-D crystals |
| `ctf_simulate` | CTF | routine | CTF for any voltage, Cs, defocus, amplitude contrast, B-factor, phase plate |
| `ctf_estimate` | CTF | routine | Defocus from a 1-D Thon ring fit (CTFFIND-style), fit resolution |
| `ctf_astig` | CTF | advanced | df1, df2 and astigmatism angle from a 2-D fit |
| `ctf_correct` | CTF | routine | Phase flipping and Wiener CTF correction |
| `motion_correct` | Movies | routine | Whole-frame iterative alignment of dose-fractionated movies |
| `motion_patch` | Movies | advanced | Patch-based local motion with a bilinear shift field (MotionCor2-style) |
| `dose_weight` | Movies | advanced | Grant & Grigorieff (2015) exposure filter |
| `pick_template` | Single particle | routine | Template matching by normalised cross-correlation, precision/recall |
| `pick_dog` | Single particle | routine | Reference-free difference-of-Gaussians picker |
| `extract` | Single particle | routine | Box particles and normalise their backgrounds |
| `class2d` | Single particle | advanced | Rotation-invariant k-means + multi-reference alignment 2-D classification |
| `fsc` | Single particle | advanced | Fourier shell/ring correlation with 0.143 and 1/2-bit criteria |
| `project` | Single particle | routine | 2-D projection of a 3-D map at any Euler angles, optional CTF |
| `tomo_reconstruct` | Tomography | advanced | Weighted back-projection and SIRT from a single-axis tilt series |
| `missing_wedge` | Tomography | advanced | Measures the z-elongation from a limited tilt range against theory |
| `tilt_align` | Tomography | advanced | Fiducial (gold bead) tracking and least-squares tilt-series alignment |
| `particle_size` | Morphometry | routine | Segment negative-stain particles/vesicles, size distribution |
| `organelle_morph` | Morphometry | routine | Organelle area/shape and membrane thickness from boundary profiles |

15 routine, 8 advanced. Six worked workflows chain them for whole tasks (negative-stain sizing, cryo-EM
pre-processing, heterogeneity, resolution, tomogram reconstruction, thin-section morphometry); the glossary has 58
terms.

![A tool page: CTF estimation](docs/img/tool_ctf_estimate.png)

## Quick start

```bash
git clone https://github.com/gddickinson/em-toolkit.git
cd em-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-web.txt
python -m emkit list
python -m emkit run ctf_estimate          # runs on the synthetic demo micrograph
```

## Run the web app

```bash
./start.sh                    # starts http://127.0.0.1:8273 in the background and opens it
./stop.sh                     # stops it
./app.sh status               # also: ./app.sh start | stop | restart  [--port N] [--open]
```

On a Mac you can also double-click **Start.command** / **Stop.command** in Finder (they run the same
commands in a Terminal window). The first start uses `$PYTHON`, `./.venv` or `python3` if it has the packages in `requirements-web.txt`;
otherwise it creates `./.venv` and installs them (about a minute). The server runs in the background (log:
`.run/web.log`); `./stop.sh` also stops one the Project Hub started from this folder. In a terminal or on Windows:
`pip install -r requirements-web.txt` then `python run_web.py` (Ctrl-C stops it).

Pick a tool, read its help (what it does, when to use it, how it works, pitfalls), hover the **?** next to any
parameter, upload a file or keep the demo data, and press **Run**. Tables download as CSV. The **CTF lab** page is a
live CTF simulator that runs in the browser.

![CTF lab](docs/img/ctflab.png)

## Command line

```bash
python -m emkit list                                   # every tool, grouped by area
python -m emkit help motion_correct                    # help, parameters with ranges, references
python -m emkit run motion_correct movie.mrcs -p pixel=1.06 -p bfactor=150 -o results/mc
python -m emkit run fsc halves.npz -p pixel=0.83
```

Each run writes `result.json`, one PNG per image and one CSV per table.

## Python API

```python
from emkit import io, registry, core_ctf

img = io.load_path("image", "micrograph.mrc")
res = registry.get("ctf_estimate").execute(img, {"pixel": 1.06, "kv": "300", "cs": 2.7})
res.save("results/ctf")
print(res.metrics)

# or call the methods directly
fit = core_ctf.fit_defocus_1d(img, pixel=1.06)
print(fit["df"], fit["fit_res"])
```

The methods live in `emkit/core_*.py` as plain functions; `INTERFACE.md` lists them.

## Static demo site

```bash
python scripts/build_static.py --out site
```

builds a static copy of the web app (tool help and each tool's demo result, computed by the Python code) that needs
no server. Running tools on your own files needs the local app.

## Input formats

| input kind | accepted files | used by |
|---|---|---|
| image | MRC (.mrc, .map; first section), TIFF, PNG, JPEG | micrograph tools, picking, morphometry |
| stack | MRC stack (.mrcs, .st, .ali), multi-page TIFF: frames x height x width | movies, particle stacks (class2d), tilt series |
| volume | MRC map or multi-page TIFF (z, y, x) | project |
| halves | `.npz` with arrays `half1`, `half2` (2-D or 3-D), or a 2-section TIFF/MRC | fsc |

Pixel sizes are entered in Angstrom per pixel. Tilt series must be ordered from the most negative to the most
positive tilt, equally spaced, with the tilt axis vertical (y). See `docs/usage_guide.md`.

## Validation summary

All numbers measured by running each tool's demo (synthetic data with ground truth) with default parameters;
`python -m pytest` re-checks them with tolerances.

| tool | test | result |
|---|---|---|
| power_spectrum | Thon ring minima vs true CTF zeros (first 4) | 0.33% mean position error |
| pixel_calibration | pixel size, nominal value 5% off | 2.1004 vs 2.1 A/px (0.017% error) |
| lattice_filter | correlation with the noise-free crystal | 0.32 -> 0.92 |
| ctf_estimate | defocus 0.9 / 1.8 / 3.0 um | errors +14 / +17 (demo) / +8 A; -48 A at 1.8 um with another seed |
| ctf_astig | df1, df2, angle (2.10 / 1.85 um, 35 deg) | +11 A, -0.4 A, 0.3 deg |
| ctf_correct | correlation with the true object (10 A) | raw 0.56, phase flip 0.81, Wiener (SNR 1) 0.72 |
| motion_correct | trajectory error, 24 frames, 8.6 px drift | 0.13 px RMS; correlation 0.30 -> 0.38 |
| motion_patch | rotating field (2 deg) | correlation 0.34 (global only) -> 0.44 (local) |
| dose_weight | mean correlation with truth, 8-3 A | 0.058 -> 0.084 |
| pick_dog / pick_template | 50 particles, 2 contamination blobs | F1 0.98 / 0.81 |
| class2d | 4 views, 400 particles; ARI at SNR 0.05 / 0.1 / 0.2 | 0.65 / 0.89 / 0.97 |
| fsc | half-map 0.143 vs true resolution (full map vs truth = 0.5) | 4.10 vs 4.07 A |
| project | numerical vs analytic projection | correlation 0.999 |
| tomo_reconstruct | correlation with the phantom, +-60 deg | WBP 0.70, SIRT 0.75 |
| missing_wedge | z-elongation at +-60 deg | 1.66 measured vs 1.55 (Radermacher formula) |
| tilt_align | shift error (3 px SD added), well-tracked tilts | 0.43 px (x), 0.22 px (y); correlation 0.31 -> 0.68 |
| particle_size | mean diameter, 45 particles | -4.4% (threshold sits inside the stain rim) |
| organelle_morph | membrane FWHM (true 7 nm); areas | 6.74 nm; 0.8% mean area error |

Weak spots, measured: 2-D classification by hard assignment degrades at SNR 0.05 (ARI 0.65); the template
picker with a generic sphere template also picks contamination edges (precision 0.76); tilts seen by fewer than 3
beads get interpolated, not measured, shifts (3 of 41 in the demo). Details in `docs/methods.md`.

![2-D classification result](docs/img/tool_class2d.png)

## Testing

```bash
python -m pytest -q                        # contract + quantitative tests
python -m ruff check .
python scripts/screenshots.py --static "" tools tool/fsc   # browser smoke test (Playwright)
```

## Project layout

```
emkit/
  core_fft.py core_ctf.py core_motion.py core_particles.py core_class2d.py core_fsc.py core_tomo.py core_morph.py
  synth_phantoms.py synth_micro.py synth_movie.py synth_tomo.py      synthetic data with ground truth
  tools/   basics lattice ctf movies picking spa tomo morph            one module per group; registers the tools
  registry.py results.py render.py io.py glossary.py workflows.py cli.py
  web/     app.py (FastAPI) + static/ (plain ES modules, CTF lab)
scripts/   build_static.py screenshots.py
tests/     contract tests + one quantitative test file per area
docs/      usage_guide.md methods.md img/
```

## Credits

Built by George Dickinson with Claude Code (Anthropic). Methods follow the published work cited on each tool page
and in `docs/methods.md`: Thon (1966); Erickson & Klug (1971); Mindell & Grigorieff (2003) and Rohou & Grigorieff
(2015, CTFFIND4); Li et al. (2013) and Zheng et al. (2017, MotionCor2); Grant & Grigorieff (2015); Voss et al.
(2009, DoG picker); Roseman (2004); Schatz & van Heel (1990); Penczek et al. (1992); Scheres (2012, RELION);
Rosenthal & Henderson (2003); van Heel & Schatz (2005); Radermacher (1988, 1992); Gilbert (1972, SIRT); Kremer et
al. (1996) and Mastronarde & Held (2017, IMOD); Unwin & Henderson (1975). All data in this repository are synthetic.

## Licence

MIT (see `LICENSE`).
