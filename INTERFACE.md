# INTERFACE: navigation map

## Top level
| Path | Purpose |
|---|---|
| `README.md` | Overview, tool table, quick start, run the web app, CLI, Python API, input formats, validation summary |
| `CLAUDE.md` | Instructions for Claude Code in this repo |
| `ROADMAP.md` / `SESSION_LOG.md` | Plans (Done / Next / Ideas) and dated session entries |
| `docs/usage_guide.md` | Inputs, the parameters that matter, worked CLI and Python examples |
| `docs/methods.md` | Per tool: algorithm, assumptions, validation as measured, references |
| `docs/img/` | Screenshots used by the README (from `scripts/screenshots.py --shots`) |
| `run_web.py` | Start the web app on http://127.0.0.1:8273 |
| `app.sh`, `start.sh`, `stop.sh`, `Start.command`, `Stop.command` | Start/stop the web app in the background (`./app.sh start\|stop\|status\|restart [--port N] [--open]`; pid, port and log in `.run/`, git-ignored); first start creates `.venv` if needed; the `.command` files are the macOS double-click versions |
| `pyproject.toml`, `requirements*.txt` | Packaging and pinned dependencies (numpy, scipy, scikit-image, scikit-learn, FastAPI) |

## Package `emkit/`
| Module | Contents |
|---|---|
| `registry.py` | `Param`, `Tool`, `register`, `get`, `all_tools`, `areas`, `LEVELS` |
| `results.py` | `Result` (`metric`, `image`, `table`, `plot`, `note`, `to_dict`, `save`) |
| `render.py` | Colour maps, `to_png_data_url`, `composite`, `slug` |
| `io.py` | Loaders by input kind (`image`, `stack`, `volume`, `table`, `text`, `halves`), `read_mrc`, `write_mrc`, `load`, `load_path` |
| `core_fft.py` | `freq_grid`, `taper`, `power_spectrum` (Welch tiles), `radial_index`, `radial_average`, `radius_to_freq`, `lowpass_filter`, `bandpass`, `fourier_shift`, `cross_corr_peak` (sub-pixel), `correlation`, `bin_image`, `display` |
| `core_ctf.py` | `wavelength`, `chi`, `ctf_1d`, `ctf_2d` (astigmatic), `ctf_zeros`, `first_zero`, `subtract_background`, `spectrum_profile`, `fit_defocus_1d`, `fit_astigmatism`, `angle_diff`, `correct` (phase flip / Wiener) |
| `core_motion.py` | `align_frames`, `apply_shifts`, `patch_align`, `local_shift_field`, `critical_exposure`, `dose_weights`, `dose_weighted_sum`, `shell_correlation` |
| `core_particles.py` | `prepare`, `disc_template`, `pick_template`, `dog_response`, `pick_dog`, `match_points`, `precision_recall_curve`, `extract`, `normalise`, `montage` |
| `core_class2d.py` | `circular_mask`, `to_polar`, `invariant_features`, `best_rotations`, `centre`, `rot_average`, `rotate_stack`, `classify`, `best_match_cc` |
| `core_fsc.py` | `soft_mask`, `fsc`, `half_bit`, `crossing`, `c_ref` |
| `core_tomo.py` | `projector` (sparse), `project_volume`, `ramp_filter`, `wbp`, `sirt`, `to_density`, `elongation_factor`, `detect_beads`, `track_beads`, `solve_alignment`, `apply_alignment`, `remove_gauge`, `shifted_correlation`, `predict_tracks`, `align_tilt_series` |
| `core_morph.py` | `segment_particles`, `measure`, `membrane_profile`, `fit_membrane` |
| `synth_phantoms.py` | `euler_matrix`, `ring_complex_spheres`, `spheres_volume`, `ring_complex`, `dimer_spheres`, `pseudo_atoms`, `rotate_volume`, `project`, `analytic_projection`, `view_library`, `CLASS_VIEWS`, `class_views`, `particle_stack` |
| `synth_micro.py` | `cryo_micrograph`, `lattice_image`, `negative_stain`, `organelles`, `paste` |
| `synth_movie.py` | `trajectory`, `movie` (drift, rotation, radiation damage, Poisson) |
| `synth_tomo.py` | `cell_slab`, `tilt_series` (counts, optional per-tilt shifts) |
| `glossary.py` | `GLOSSARY` (58 terms) |
| `workflows.py` | `WORKFLOWS` (6 workflows with roles) |
| `cli.py` / `__main__.py` | `python -m emkit list / help TOOL / run TOOL [FILE] -p k=v -o DIR` |

## Tools by module (`emkit/tools/`)
| Module | Tools (area) |
|---|---|
| `basics.py` | `power_spectrum`, `bandpass`, `denoise` (Image basics); helpers `thon_minima`, `wiener_denoise`, `denoise` |
| `lattice.py` | `pixel_calibration`, `lattice_filter` (Image basics); helpers `lattice_peaks`, `calibrate`, `lattice_filter` |
| `ctf.py` | `ctf_simulate`, `ctf_estimate`, `ctf_astig` (advanced), `ctf_correct` (CTF) |
| `movies.py` | `motion_correct`, `motion_patch` (advanced), `dose_weight` (advanced) (Movies) |
| `picking.py` | `pick_template`, `pick_dog`, `extract` (Single particle) |
| `spa.py` | `class2d` (advanced), `fsc` (advanced), `project` (Single particle) |
| `tomo.py` | `tomo_reconstruct`, `missing_wedge`, `tilt_align` (all advanced; Tomography); helper `wedge_elongation` |
| `morph.py` | `particle_size`, `organelle_morph` (Morphometry) |
| `_common.py` | `unpack` (demo dict vs upload), shared `Param`s (pixel, kV, Cs, amplitude contrast), `crop_center`, `log_spectrum`, `split_view` |

## Web `emkit/web/`
| File | Contents |
|---|---|
| `app.py` | FastAPI app: `/api/info`, `/api/tools`, `/api/demo/{id}` (cached), `POST /api/run/{id}`, glossary, workflows, docs; `STATIC_ENDPOINTS` |
| `static/index.html` | Shell, nav (Tools, Workflows, CTF lab, Glossary, Docs) |
| `static/core.js`, `style.css` | Shared kit (do not edit) |
| `static/style_app.css` | Accent colours and page styles |
| `static/main.js` | Lazy routes, mode label, background |
| `static/home.js`, `tools.js`, `result.js`, `plot.js`, `md.js`, `docs.js`, `workflows.js`, `static_api.js` | Template pages (home, tool catalogue and tool pages, result rendering, docs, glossary) |
| `static/ctf.js` (+ `ctf.test.mjs`) | CTF formulas in JavaScript (same as `core_ctf.py`) |
| `static/ctflab.js` | Interactive CTF lab page (sliders -> 2-D Thon rings + 1-D CTF) |
| `static/background.js` | Faint "breathing" Thon-ring background (off under reduced motion) |
| `static/icon.svg` | Thon-ring icon |

## Scripts
| File | Purpose |
|---|---|
| `scripts/build_static.py` | Export the static demo site (real API responses as JSON) |
| `scripts/screenshots.py` | Playwright smoke test of routes (console errors, phone width) and README screenshots |

## Tests (`tests/`)
| File | Checks |
|---|---|
| `test_registry.py`, `test_web.py` | Contract: every tool documented and its demo runs; API endpoints, static build, JS tests |
| `test_basics.py` | Sub-pixel shift, Thon minima vs CTF zeros, filters, denoisers, pixel calibration (< 0.5%), lattice filter, MRC/halves loaders |
| `test_ctf.py` | Wavelengths, first zero, defocus within 1% at 3 defoci, astigmatism, phase flip, bad inputs |
| `test_movies.py` | Trajectory < 0.3 px, patch beats global, Ne values, dose weighting gain, 1-frame error |
| `test_particles.py` | Picker precision/recall, matching edge cases, extraction/normalisation, class2d ARI, FSC 0.143 vs truth, projection |
| `test_tomo.py` | Mass conservation, adjoint, WBP/SIRT quality, missing-wedge vs theory, fiducial alignment |
| `test_morph.py` | Negative-stain sizes, empty image, membrane thickness |

## Data flow
input file -> `io.load(kind)` -> `Tool.execute` -> `tools/<area>._run` -> `core_*` functions -> `Result` ->
CLI (`Result.save`: JSON, PNG, CSV) / web API (JSON) / static site (pre-computed JSON).
Without a file, `Tool.demo()` builds synthetic data with `synth_*` and the result adds errors vs the ground truth.
