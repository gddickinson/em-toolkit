# Electron Microscopy Toolkit: Roadmap

## Done
- [x] Tool registry, CLI, web app (tool pages with tooltips and help), static demo site, tests
- [x] 23 tools in 6 areas (15 routine, 8 advanced), each with a synthetic demo that reports errors vs ground truth
- [x] MRC reader/writer; `halves` input kind for FSC
- [x] 6 workflows with job roles; 58-term glossary
- [x] CTF lab: live in-browser CTF simulator; Thon-ring background and icon
- [x] Quantitative tests per area; README, usage guide, methods with measured validation

## Next
- [ ] Soft (probabilistic) assignment in `class2d` to stabilise classes at SNR <= 0.05
- [ ] Mirror and shift search in multi-reference alignment
- [ ] Read the pixel size from MRC headers and offer it as the default
- [ ] Tilt-axis angle and magnification in `tilt_align`; patch tracking for fiducial-less series
- [ ] Local resolution map (windowed FSC) and phase-randomised masked FSC
- [ ] CTF estimation of tilted images (per-tilt defocus gradient) for tomography

## Ideas
- [ ] 3-D reconstruction from 2-D class averages with known angles (direct Fourier inversion)
- [ ] Subtomogram averaging demo that fills the missing wedge
- [ ] Ice-thickness estimate from the zero-loss / unfiltered intensity ratio
- [ ] Learned denoising and picking as optional extras (torch), never required
