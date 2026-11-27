"""Worked workflows: which tools to chain for a common task, and why (shown on the Workflows page).

Each workflow: id, title, goal (one sentence), roles (job titles that do this work), steps [{tool, why}].
Every `tool` must be a registered tool id (checked by tests/test_registry.py).
"""
WORKFLOWS = [
    {"id": "negative-stain-sizing", "title": "Negative-stain screening and particle sizing",
     "goal": "Check a new protein or vesicle preparation: is it monodisperse, the expected size, free of aggregates?",
     "roles": ["Electron microscopy core specialist", "Structural biologist", "Application scientist (EM vendor)"],
     "steps": [
         {"tool": "pixel_calibration", "why": "Confirm the pixel size at this magnification (e.g. catalase crystals) "
          "so sizes are in true nanometres."},
         {"tool": "power_spectrum", "why": "Check focus and drift: rings should be round and visible."},
         {"tool": "bandpass", "why": "Remove uneven stain background and noise so particles stand out."},
         {"tool": "particle_size", "why": "Segment particles and get the size distribution (mean, SD, CV)."},
         {"tool": "pick_dog", "why": "Count particles per image to judge concentration and spreading for cryo "
          "grids."}]},
    {"id": "cryo-preprocessing", "title": "Cryo-EM micrograph pre-processing",
     "goal": "Turn raw dose-fractionated movies into motion-corrected, CTF-characterised micrographs with picked "
             "particles.",
     "roles": ["Cryo-EM scientist", "Image processing scientist", "Electron microscopy core specialist"],
     "steps": [
         {"tool": "motion_correct", "why": "Align the frames to remove drift and beam-induced motion."},
         {"tool": "motion_patch", "why": "For high-resolution projects, also correct motion that varies across the "
          "image."},
         {"tool": "dose_weight", "why": "Weight frames by radiation damage so late frames add only low resolution."},
         {"tool": "ctf_estimate", "why": "Measure defocus and fit resolution; reject micrographs that fail."},
         {"tool": "ctf_astig", "why": "Model astigmatism per micrograph (and flag the microscope if it is large)."},
         {"tool": "pick_dog", "why": "First, reference-free picking."},
         {"tool": "pick_template", "why": "Re-pick with templates (class averages) for better precision."},
         {"tool": "extract", "why": "Box and normalise the particles for 2-D classification."}]},
    {"id": "heterogeneity", "title": "2-D classification to assess sample heterogeneity",
     "goal": "Find out whether the particles are one complex in many views or a mixture of species and junk.",
     "roles": ["Structural biologist", "Cryo-EM scientist", "Image processing scientist"],
     "steps": [
         {"tool": "extract", "why": "Start from normalised, centred particle boxes."},
         {"tool": "ctf_correct", "why": "Phase-flip so particle contrast is consistent across defocus values."},
         {"tool": "class2d", "why": "Classify and average; read the classes for views, junk and extra species."},
         {"tool": "project", "why": "Compare class averages with projections of a known or predicted model."}]},
    {"id": "resolution", "title": "Resolution assessment with FSC",
     "goal": "Report a defensible resolution for a reconstruction and understand what limits it.",
     "roles": ["Cryo-EM scientist", "Structural biologist", "Image processing scientist"],
     "steps": [
         {"tool": "fsc", "why": "Correlate the two independent half-maps; read the 0.143 and 1/2-bit crossings."},
         {"tool": "ctf_simulate", "why": "See how the B-factor envelope limits high-resolution contrast, to judge "
          "whether more data or better images would help."},
         {"tool": "dose_weight", "why": "Check that radiation damage is handled: dose weighting raises "
          "high-resolution correlation."}]},
    {"id": "tomogram", "title": "Tomogram reconstruction",
     "goal": "Reconstruct a 3-D tomogram from a tilt series and know which features to trust.",
     "roles": ["Cryo-EM scientist (cryo-ET)", "Electron microscopy core specialist", "Image processing scientist"],
     "steps": [
         {"tool": "tilt_align", "why": "Track gold fiducials and remove the per-tilt shifts."},
         {"tool": "ctf_correct", "why": "Correct the CTF of each tilt image (phase flip) for higher-resolution "
          "tomograms."},
         {"tool": "tomo_reconstruct", "why": "Reconstruct by WBP (quantitative) or SIRT (smoother, for viewing)."},
         {"tool": "missing_wedge", "why": "Understand the z-elongation and streaks before interpreting shapes."},
         {"tool": "denoise", "why": "Denoise slices for annotation and figures (never for measurement)."}]},
    {"id": "thin-section-morphometry", "title": "Thin-section morphometry of organelles",
     "goal": "Measure mitochondrial size, shape and membrane thickness across conditions in resin sections.",
     "roles": ["Electron microscopy core specialist", "Cell biologist (imaging)", "Application scientist (EM vendor)"],
     "steps": [
         {"tool": "pixel_calibration", "why": "Calibrate the magnification used for the whole study."},
         {"tool": "denoise", "why": "Reduce noise if the images were recorded at low dose."},
         {"tool": "organelle_morph", "why": "Segment organelles; measure area, axes, aspect ratio and membrane "
          "FWHM."}]},
]
