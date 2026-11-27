"""Tool modules. Importing this package registers every tool (see registry.py), in this order:

- basics.py    power_spectrum, bandpass, denoise                       (Image basics)
- lattice.py   pixel_calibration, lattice_filter                        (Image basics)
- ctf.py       ctf_simulate, ctf_estimate, ctf_astig, ctf_correct      (CTF)
- movies.py    motion_correct, motion_patch, dose_weight               (Movies)
- picking.py   pick_template, pick_dog, extract                        (Single particle)
- spa.py       class2d, fsc, project                                   (Single particle)
- tomo.py      tomo_reconstruct, missing_wedge, tilt_align             (Tomography)
- morph.py     particle_size, organelle_morph                          (Morphometry)
- _common.py   shared parameters and display helpers (no tools)
"""
from . import basics, lattice, ctf, movies, picking, spa, tomo, morph  # noqa: F401
