# Methods and validation

For each tool: the algorithm, its assumptions, and how it was checked on synthetic data with known ground truth.
All numbers below were measured by running the code (each tool's demo with default parameters unless stated);
`tests/test_*.py` re-check them with tolerances.

## Synthetic data

- **Phantoms** (`synth_phantoms.py`): a made-up "ring complex" built only from uniform spheres (7-membered ring,
  3-sphere stalk, off-axis knob), so any projection is known analytically; a dimer of two spheres as a second
  species; a "pseudo-atom" map (1500 Gaussians, sigma 0.8 voxel, inside an ellipsoid) with detail at all resolutions.
- **Cryo-EM micrographs** (`synth_micro.cryo_micrograph`): projections of the ring complex at random orientations in
  white-noise "amorphous ice", imaged in the weak-phase approximation I = 1 + 2 IFFT(CTF x FFT(phase)), with Poisson
  shot noise at a chosen dose. Optional contamination blobs.
- **Lattices**: 2-D crystals synthesised from structure factors of a 3-blob motif (exactly periodic).
- **Negative stain**: stain-excluding discs (log-normal diameters) with stain pooling at the rim, exp(-stain)
  transmission, Poisson noise.
- **Organelles**: mitochondrion-like ellipses with a Gaussian-trough membrane of known FWHM, darker matrix, cristae.
- **Movies** (`synth_movie.py`): a clean micrograph shifted along a known trajectory (fast early motion + steady
  drift + jitter), optionally rotating (local motion); radiation damage exp(-N / 2 Ne(k)) per frame; Poisson noise.
- **Tilt series** (`synth_tomo.py`): a (40, 64, 128) voxel slab with vesicles, a filament, ribosome-sized blobs and gold
  beads, projected with the same projector used for reconstruction, counts = dose x exp(-0.06 x density), Poisson.

Limitations of the simulations: no detector MTF, no inelastic scattering or energy filter, CTF-free particle stacks
(treated as already phase-flipped), and the movie damage model is the same one used for dose weighting. The demos
therefore test that each method is implemented correctly and behaves as described, not how it performs on every
kind of real data.

## Image basics

### power_spectrum
Welch-averaged |FFT|^2 over overlapping square tiles (mean-subtracted, Tukey-tapered), centred; rotational average in
1-px rings; k = r / (N x pixel). Thon ring minima: local minima of the background-subtracted, RMS-normalised amplitude
profile deeper than -1 and beyond 40 A. **Validation:** on a 1024 px, 1.5 A/px, 1.5 um micrograph the first four
minima lie 0.33% (mean) from the true CTF zeros (first zero 17.45 A measured vs 17.37 A true).

### bandpass
Gaussian (H = 0.5 at k = 1/res) or Butterworth (order 4) low-pass, high-pass = 1 - low-pass. **Validation:** a
15-300 A band-pass raises the correlation with the noise-free image from 0.25 to 0.50 (25 e/A^2 demo).

### denoise
Gaussian blur; radially symmetric Wiener filter W = S / (S + N) with N from the median of the outer 20% of the
radial power spectrum (white shot noise) and S = P - N; non-local means (scikit-image, h = 0.8 sigma, sigma from
the MAD of neighbour differences). **Validation:** correlation with the noise-free image 0.32 raw -> 0.63 (Wiener);
the table on the tool page lists all three. Assumption: the highest frequencies hold only noise.

### pixel_calibration
Strong spectrum peaks (peak / 9x9 median background > threshold), sub-pixel parabolic refinement on log power; the
reflection whose spacing at the nominal pixel size is closest to the known spacing is chosen; its 2nd-4th orders,
when present, refine |g| as sum(r_m) / sum(m). pixel = d_known x |g| / N. **Validation:** lattice with a = 68.5 A,
b = 87.5 A at 2.1 A/px, noise 2 x signal SD, nominal 2.0 A/px: 2.1004 A/px (0.017% error); using the 87.5 A edge also
gives < 0.5% (test). Not handled: anisotropic magnification, lattice distortion.

### lattice_filter
Keep discs of radius r Fourier pixels around peaks above the ratio threshold (plus DC); inverse FFT. **Validation:**
crystal with noise 3 x signal SD: correlation with the noise-free lattice 0.32 -> 0.92 (72 spots at threshold 20).
At threshold 4 the mask admits 400 noise spikes and the correlation drops to 0.84.

## CTF

Model (`core_ctf.py`): lambda = 12.2643 / sqrt(V (1 + 0.978466e-6 V)); chi = pi lambda df k^2 - (pi/2) Cs lambda^3
k^4 + asin(A) + phase shift; CTF = -sin(chi) exp(-B k^2 / 4); astigmatism df(theta) = mean + (df1 - df2)/2 cos 2(theta
- angle). Positive defocus = underfocus.

### ctf_simulate
Evaluates the model. **Validation:** wavelengths at 80/120/200/300 kV agree with tabulated values to < 2e-5 A
(0.01969 A at 300 kV); with Cs = 0 and A = 0 the first zero equals sqrt(1 / (lambda df)); the JavaScript CTF lab uses
the same formulas (node test: first zero 17.37 A at 1.5 um).

### ctf_estimate
Tile-averaged (512 px) spectrum, rotational average of the amplitude, background = running mean over N/40 px,
residual divided by its running RMS; score = Pearson correlation with CTF^2 in the band 30-5 A; exhaustive search
in 100 A steps then bounded scalar refinement. Fit resolution = last k where the windowed correlation stays > 0.3.
**Validation:** errors at 0.9, 1.8 and 3.0 um underfocus: +14, -48 and +8 A (test seeds); the demo (1.8 um) +17 A,
fit correlation 0.91, fit resolution 4.2 A. Assumes no strong astigmatism.

### ctf_astig
2-D background-subtracted amplitude spectrum (256 px tiles, radial background), correlation with the astigmatic
CTF^2 in the band; grid over mean defocus (1-D estimate +-750 A), astigmatism 0-3000 A (250 A steps) and angle (10
deg), then Nelder-Mead on all three. **Validation:** truth 2.100 / 1.850 um at 35 deg: errors +11 A, -0.4 A, 0.3 deg.

### ctf_correct
Phase flip F x sign(CTF); Wiener F x CTF / (CTF^2 + 1/SNR). **Validation:** high-dose, thin-ice demo (2.5 um),
correlation with the true projected potential after a 10 A low-pass: raw (inverted) 0.56, phase flip 0.81, Wiener
0.72 at SNR 1 (0.85 at SNR 10; the tool shows the scan). The best SNR depends on dose and ice.

## Movies

### motion_correct
All frames Fourier transformed once; for each frame, cross-correlation with the sum of the other frames (at their
current shifts) multiplied by exp(-B k^2/4) (B = 150 A^2), peak with 3-point parabolic sub-pixel refinement; repeat
until shifts change < 0.01 px (max 6 rounds); shifts relative to their mean; Fourier-shift and sum. **Validation:**
24 frames, 1.2 e/A^2/frame, 8.6 px net drift: trajectory RMS error 0.13 px; correlation with the noise-free image
0.30 (raw sum) -> 0.38 (aligned). A 16-frame 384 px movie gives < 0.3 px (test).

### motion_patch
Global alignment, then 3 x 3 patches with 50% overlap (mean-subtracted and tapered), each aligned with B = 500 A^2;
per frame and axis a bilinear model c0 + c1 x + c2 y + c3 xy fitted by least squares; cubic-spline resampling.
**Validation:** field rotating by 2 deg over 16 frames (edges move ~5 px more than the centre): correlation with
the truth warped to the mean position 0.34 (global only) -> 0.44. Development note: tapering patches without first
subtracting their mean created a fixed pattern that pulled all shifts to zero; fixed before release.

### dose_weight
Critical exposure Ne(k) = 0.245 k^-1.665 + 2.81 e/A^2 (x0.8 at <= 200 kV); weights q = exp(-N_mid / 2 Ne);
sum q F / sqrt(sum q^2) x sqrt(n). **Validation:** 30 frames x 1.5 e/A^2 with damage simulated by the same model:
mean correlation with the undamaged image between 8 and 3 A rises from 0.058 to 0.084 (+44%); low resolution
unchanged. Because the damage model and the filter are the same, this checks the implementation, not the model.

## Single particle

### pick_template / pick_dog
Shared preparation: bin 2, Gaussian low-pass to 20 A, standardise, invert. Template matching: skimage
`match_template` (fast NCC, Lewis 1995) with a projected-sphere template of 0.9 diameters, peaks >= threshold and
>= 0.8 diameters apart. DoG: G(s1) - G(1.6 s1) with s1 = radius / sqrt(2) / sqrt(1.6), z-scored by the MAD.
Matching to truth: one-to-one nearest neighbours within half a diameter. **Validation (768 px, 50 particles, 2
contamination blobs, 20 e/A^2, 2.5 um):** DoG recall 0.96, precision 1.00 (F1 0.98); template recall 0.88,
precision 0.76 (F1 0.81). The sphere template also scores contamination edges and particle fringes.

### extract
DoG picks -> boxes of 1.8 x diameter (even); edge boxes skipped; background = pixels outside the particle radius;
(box - mean) / SD, inverted for dark particles. **Validation:** 48 boxes, all centred on true particles; background
mean 0 and SD 1 exactly by construction.

### class2d
Normalise, circular soft mask, translational centring on the rotational average (2 rounds); polar resampling (72
angles); rotation-invariant features |FFT_theta| (orders 0-11, weighted by sqrt(r)); PCA (10) + k-means (10 starts);
seed references by rotationally aligning each cluster to its most central member; then multi-reference alignment
(polar FFT cross-correlation over all angles, references low-passed with a 1.2 px Gaussian) with hard assignment
for 5 rounds. **Validation:** 400 particles, 48 px, 4 views (ring complex top/side/50 deg, dimer), random rotations,
+-2 px shifts: adjusted Rand index 0.65 / 0.89 / 0.97 at SNR 0.05 / 0.1 / 0.2 (demo SNR 0.1: purity 0.96; each class
average correlates 0.94-0.96 with its true view). At SNR 0.05 the side and tilted views of the same complex share
members; soft (maximum-likelihood) assignment, as in RELION/cryoSPARC, would do better. No mirrors, no CTF.
Development note: an earlier version rotated particles in the wrong direction after the polar search, which left the
averages rotationally blurred (ARI 0.77 at SNR 0.1); found from the class-average images and fixed (now tested).

### fsc
FSC per integer shell; thresholds 0.143, 0.5 and the 1/2-bit curve with n = voxels per shell; first downward crossing
interpolated linearly. Optional soft spherical mask. **Validation:** pseudo-atom map, 64^3 at 1.2 A, B = 100 A^2, noise
SD = signal SD per half: half-map 0.143 resolution 4.10 A vs the true 0.5 crossing of the averaged map against the
truth 4.07 A (Rosenthal & Henderson relation confirmed); 1/2-bit 4.27 A; across three noise levels the two agree
within 3%.

### project
ZYZ rotation by trilinear interpolation (scipy affine_transform) and sum along z. **Validation:** correlation with the
analytic sphere projection 0.999 at three orientations; maximum pixel error 6% of the peak (voxelisation).

## Tomography

Projector: sparse matrix A for each x-z slice, pixel-driven with linear interpolation, u = x cos t + z sin t; all y
slices are processed as matrix columns. Counts -> density: ln(I0/I) with I0 = 95th percentile of the smoothed tilt.

### tomo_reconstruct
WBP: ramp |k| filter (Hamming-apodised, zero-padded to 2N) along x, A^T, scaled by the angular step. SIRT:
x <- x + C A^T R (b - A x) with inverse row/column sums, optional non-negativity (on in the tool). **Validation:**
cell slab, -60..60 deg in 3 deg steps, 60 counts/px: correlation with the phantom WBP 0.70, SIRT (20 iterations,
non-negative) 0.75; noiseless +-90 deg WBP 0.96. Without non-negativity SIRT degraded with iterations on this demo
(0.66 at 10, 0.54 at 50), because noise and the slab edges are fitted.

### missing_wedge
Five Gaussian points (sigma 1.5 px) in a 96 x 96 x-z slice, tilt +-a in the given step, WBP; elongation = FWHM along
z / FWHM along x through each point. Theory: e = sqrt((a + sin a cos a)/(a - sin a cos a)) (Radermacher 1988).
**Validation (2 deg steps, measured vs theory):** 40 deg 2.65 vs 2.41; 50 deg 2.00 vs 1.90; 60 deg 1.66 vs 1.55;
70 deg 1.39 vs 1.31; 80 deg 1.16 vs 1.13; full range 1.00. Measured values are 3-10% above the formula (finite
object size, WBP streaks).

### tilt_align
Beads: Gaussian-smoothed density minus a local mean, peaks above median + 6 MAD (up to 30). Tracking outwards from
zero tilt with a median-offset prediction and mutual-nearest matching; linear least squares for bead X, Y, Z and
per-tilt dx, dy (zero at zero tilt); outliers > 3 x median residual removed (3 rounds); the fitted model then
re-predicts every bead in every tilt (2 rounds) to fill gaps; tilts with < 3 beads get interpolated shifts.
Shifts are determined only up to a sin t + b (cos t - 1) in x, which moves the volume; this part is removed before
comparing with the truth. **Validation:** random shifts SD 3 px: RMS error on well-tracked tilts 0.43 px (x) and
0.22 px (y), residual 0.67 px; correlation with the phantom (best translation) 0.31 -> 0.68 (perfectly aligned: 0.70).
In the demo 3 of 41 tilts had < 3 beads; their interpolated shifts can be off by several pixels. Not modelled:
tilt-axis angle, magnification change, specimen deformation.

## Morphometry

### particle_size
Gaussian blur, Otsu threshold, hole filling, opening, distance-transform watershed, border clearing, minimum size;
equivalent diameter sqrt(4 A / pi). **Validation:** 45 particles (mean 18 nm, CV 0.25, 4 A/px): all 45 found, no false
objects; mean signed diameter error -4.4% (the Otsu boundary sits inside the stain rim); measured CV 0.22 vs 0.21
for the simulated diameters (mean 17.1 vs 17.9 nm).

### organelle_morph
Segmentation as above (dark objects, no splitting); signed distance to the smoothed outline; mean intensity in 0.25
px distance bins within +-10 px; fit baseline + tanh step + Gaussian trough; FWHM = 2.355 sigma; outline moved to
the trough centre before measuring areas. **Validation:** five organelles, membrane FWHM 7.0 nm at 2 nm/px: measured
6.74 nm (mean; range 6.5-6.9 nm); area error 0.8% (mean absolute) vs the simulated ellipses.

## References

- Amos L.A., Henderson R., Unwin P.N.T. (1982) Prog Biophys Mol Biol 39:183-231.
- Bepler T. et al. (2020) Topaz-Denoise. Nat Commun 11:5208.
- Buades A., Coll B., Morel J.-M. (2005) A non-local algorithm for image denoising. CVPR 2:60-65.
- Chen S. et al. (2013) High-resolution noise substitution. Ultramicroscopy 135:24-35.
- Crowther R.A., DeRosier D.J., Klug A. (1970) Proc R Soc Lond A 317:319-340.
- Erickson H.P., Klug A. (1971) Phil Trans R Soc Lond B 261:105-118.
- Gilbert P. (1972) Iterative methods for three-dimensional reconstruction. J Theor Biol 36:105-117.
- Grant T., Grigorieff N. (2015) Measuring the optimal exposure for single particle cryo-EM. eLife 4:e06980.
- Kremer J.R., Mastronarde D.N., McIntosh J.R. (1996) IMOD. J Struct Biol 116:71-76.
- Lewis J.P. (1995) Fast normalized cross-correlation. Vision Interface 95:120-123.
- Li X. et al. (2013) Electron counting and beam-induced motion correction. Nat Methods 10:584-590.
- Mastronarde D.N. (1997) Dual-axis tomography. J Struct Biol 120:343-352.
- Mastronarde D.N., Held S.R. (2017) Automated tilt series alignment in IMOD. J Struct Biol 197:102-113.
- Mindell J.A., Grigorieff N. (2003) Accurate determination of local defocus. J Struct Biol 142:334-347.
- Otsu N. (1979) IEEE Trans Syst Man Cybern 9:62-66.
- Penczek P., Radermacher M., Frank J. (1992) Ultramicroscopy 40:33-53.
- Radermacher M. (1988) J Electron Microsc Tech 9:359-394.
- Radermacher M. (1992) Weighted back-projection methods. In: Frank J. (ed.) Electron Tomography, Plenum, 91-115.
- Rohou A., Grigorieff N. (2015) CTFFIND4. J Struct Biol 192:216-221.
- Roseman A.M. (2004) FindEM. J Struct Biol 145:91-99.
- Rosenthal P.B., Henderson R. (2003) J Mol Biol 333:721-745.
- Schatz M., van Heel M. (1990) Invariant classification of molecular views. Ultramicroscopy 32:255-264.
- Scheres S.H.W. (2012) RELION. J Struct Biol 180:519-530.
- Thon F. (1966) Z Naturforsch A 21:476-478.
- Unwin P.N.T., Henderson R. (1975) J Mol Biol 94:425-440.
- van Heel M., Schatz M. (2005) Fourier shell correlation threshold criteria. J Struct Biol 151:250-262.
- Voss N.R. et al. (2009) DoG Picker and TiltPicker. J Struct Biol 166:205-213.
- Zheng S.Q. et al. (2017) MotionCor2. Nat Methods 14:331-332.
