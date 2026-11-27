"""Electron Microscopy Toolkit: TEM, cryo-EM and electron tomography analysis: power spectra and CTF estimation,
motion correction, particle picking, 2-D classification, FSC resolution, tilt-series reconstruction and morphometry.

Subpackages and modules:
- registry.py  Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py   Result (metrics, images, tables, plots, notes; save to a folder)
- render.py    arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py        input loaders by kind (image, stack, volume, table, text, halves) incl. a minimal MRC reader/writer
- core_fft.py, core_ctf.py, core_motion.py, core_particles.py, core_class2d.py, core_fsc.py, core_tomo.py,
  core_morph.py   the methods (pure functions, importable and unit-tested)
- synth_phantoms.py, synth_micro.py, synth_movie.py, synth_tomo.py   synthetic data with ground truth
- tools/       one module per group of tools; importing it registers them
- cli.py       `python -m emkit list | help TOOL | run TOOL [FILE]`
- web/         FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
