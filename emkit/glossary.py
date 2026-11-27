"""Glossary shown on the Glossary page and used for tooltips on terms (keep entries one or two sentences)."""
GLOSSARY = {
    "Amplitude contrast": "The small part of image contrast (about 7-10% in ice, more in stain) from electrons "
    "scattered outside the objective aperture; unlike phase contrast it is present even in focus.",
    "Angstrom (A)": "0.1 nm. Atoms are 1-2 A apart; secondary structure appears around 4-8 A resolution.",
    "Astigmatism": "A lens fault that makes the focus differ with direction, so Thon rings become ellipses. Corrected "
    "with the stigmators and modelled as df1, df2 and an angle.",
    "B-factor": "A number (A^2) describing how fast contrast fades with resolution, as exp(-B k^2/4). Used for the CTF "
    "envelope, for map sharpening and to low-pass cross-correlations.",
    "Back-projection": "Smearing each projection back through the volume along the direction it was recorded; the "
    "basic step of tomographic and single-particle reconstruction.",
    "Beam-induced motion": "Movement of the ice and particles caused by the electron beam itself (charging, stress "
    "release), largest in the first frames of an exposure.",
    "Binning": "Averaging n x n blocks of pixels: makes images smaller and less noisy but halves Nyquist for n = 2.",
    "Class average": "The average of many aligned particle images that show the same view; noise averages out and "
    "the projection of the molecule appears.",
    "Contrast transfer function (CTF)": "How strongly each spatial frequency of the specimen appears in the image. "
    "It oscillates with frequency (Thon rings) and depends on defocus, voltage and Cs.",
    "Critical exposure": "The electron dose after which the signal at a given resolution has faded to 1/e "
    "(Grant & Grigorieff 2015): a few e/A^2 at 3 A, hundreds at 30 A.",
    "Cross-correlation": "A similarity score computed for every relative shift (fast via FFT); its peak gives the "
    "shift that best aligns two images.",
    "Cryo-EM": "Electron microscopy of samples frozen fast enough that water becomes glass-like (vitreous) ice, so "
    "molecules are seen hydrated and unstained.",
    "Cryo-ET": "Cryo-electron tomography: recording a tilt series of a frozen sample (often a cell or lamella) and "
    "reconstructing it in 3-D.",
    "Cs (spherical aberration)": "The lens defect by which rays far from the axis focus more strongly; adds a k^4 "
    "term to the CTF phase. About 2.7 mm on many 300 kV microscopes.",
    "Defocus": "How far the objective lens is focused away from the specimen (here positive = underfocus). It turns "
    "invisible phase shifts into visible contrast, at the cost of CTF oscillations.",
    "Difference of Gaussians (DoG)": "Subtracting two blurred copies of an image: a band-pass filter that highlights "
    "blobs of one size; used for reference-free particle picking.",
    "Dose (exposure)": "Number of electrons per square Angstrom (e/A^2) that hit the sample. Cryo-EM uses 30-60 "
    "e/A^2 in total because radiation damage destroys fine detail.",
    "Dose fractionation": "Recording an exposure as a movie of many short frames so motion can be corrected and "
    "frames weighted by dose afterwards.",
    "Dose weighting": "Combining movie frames with frequency-dependent weights so early (undamaged) frames supply the "
    "high-resolution detail.",
    "Envelope function": "The fading of the CTF at high spatial frequency caused by partial coherence, drift, "
    "vibration and detector response; often summarised as a B-factor.",
    "Euler angles": "Three angles (rot, tilt, psi in RELION's ZYZ convention) giving a particle's 3-D orientation.",
    "Fiducial": "A dense marker (usually 5-15 nm gold beads) added to a sample so tilt images can be aligned to each "
    "other.",
    "Fourier transform (FFT)": "Represents an image as a sum of waves of different spatial frequencies and directions; "
    "the FFT is the fast algorithm to compute it.",
    "FSC (Fourier shell correlation)": "Correlation between two independent half-maps in shells of spatial frequency; "
    "the resolution is where it drops below 0.143 (or the 1/2-bit curve). FRC is the 2-D version.",
    "Gold standard": "Refining two halves of the data completely independently so their FSC measures real, not "
    "overfitted, signal.",
    "Ground truth": "The known correct answer for synthetic data, used to measure how well a method works.",
    "Half-bit criterion": "An FSC threshold (van Heel & Schatz 2005) that depends on the number of voxels per shell, "
    "requiring more correlation where shells are small.",
    "Half-map": "A reconstruction from a random half of the particles; two half-maps are compared to measure "
    "resolution.",
    "Ice thickness": "Thickness of the vitreous ice layer; thin ice (20-50 nm) gives the best contrast, thick ice "
    "scatters more and blurs Thon rings.",
    "Lattice (2-D crystal)": "A regular repeating arrangement of molecules; its Fourier transform is a pattern of "
    "sharp spots at the reciprocal-lattice positions.",
    "MAD": "Median absolute deviation: a noise estimate that ignores outliers (x 1.4826 ~ standard deviation).",
    "Magnification calibration": "Measuring the true pixel size at the specimen (A/px), e.g. from a known lattice "
    "spacing, rather than trusting the nominal value.",
    "Missing wedge": "The region of Fourier space a limited tilt range (typically +-60 deg) never records; it "
    "elongates tomogram features along the beam direction.",
    "Motion correction": "Aligning the frames of a movie to each other before summing them, to remove blur from drift "
    "and beam-induced motion.",
    "MRC format": "The standard EM file format for images, stacks and maps: a 1024-byte header (size, mode, pixel "
    "size) followed by raw numbers.",
    "Negative stain": "Embedding particles in a heavy-metal salt (uranyl acetate, uranyl formate) that surrounds but "
    "does not enter them, so they appear bright on dark. Fast, high contrast, low resolution (~20 A).",
    "Normalised cross-correlation (NCC)": "Cross-correlation divided by the local standard deviations, so it lies "
    "between -1 and 1 regardless of image brightness; used in template matching.",
    "Nyquist frequency": "The highest spatial frequency a pixel size can record: 1/(2 x pixel size). Resolution "
    "cannot be better than twice the pixel size.",
    "Phase contrast": "Contrast from interference between scattered and unscattered electrons, made visible by "
    "defocus; the main contrast mechanism for unstained biological samples.",
    "Phase flipping": "CTF correction that multiplies every Fourier component by the sign of the CTF, so contrast "
    "reversals are undone (amplitudes are left as they are).",
    "Phase plate": "A device in the back focal plane that adds a 90 deg phase shift, giving strong low-resolution "
    "contrast close to focus.",
    "Pixel size": "The distance at the specimen that one image pixel represents (A/px), set by the magnification.",
    "Power spectrum": "The squared magnitude of the Fourier transform: how much of each spatial frequency an image "
    "contains. Thon rings appear in it.",
    "Precision and recall": "For picking: precision = fraction of picks that are real particles; recall = fraction "
    "of real particles that were picked.",
    "Projection": "The 2-D image formed by summing density along the beam direction; an EM image is (to a good "
    "approximation) a projection of the specimen.",
    "Projection-slice theorem": "The Fourier transform of a 2-D projection equals a central slice through the 3-D "
    "Fourier transform of the object; the basis of 3-D reconstruction.",
    "Radiation damage": "Destruction of chemical bonds by the electron beam; fine detail is lost first, which limits "
    "the usable dose.",
    "Resolution": "The finest detail (in A) that can be trusted in an image or map; smaller numbers are better.",
    "SIRT": "Simultaneous iterative reconstruction technique: starts from a blank volume and repeatedly corrects it "
    "so its projections match the measured tilt images.",
    "Signal-to-noise ratio (SNR)": "Signal variance divided by noise variance. Single cryo-EM particle images have "
    "SNR around 0.01-0.1: the molecule is barely visible until thousands are averaged.",
    "Spatial frequency": "How finely an image feature varies, in cycles per Angstrom (1/A); resolution d = 1/k.",
    "Thon rings": "Concentric light and dark rings in the power spectrum of a defocused image, caused by the CTF; "
    "their spacing gives the defocus.",
    "Tilt series": "A set of images of the same area recorded at different specimen tilt angles, used to reconstruct "
    "a tomogram.",
    "2-D classification": "Sorting particle images into groups of similar views and averaging each group; used to "
    "clean data sets and judge sample quality.",
    "Underfocus": "Focusing the objective slightly beyond the specimen (positive defocus here); standard in cryo-EM "
    "because it gives dark particles with strong low-resolution contrast.",
    "Vitreous ice": "Non-crystalline (glass-like) ice formed by plunge-freezing; it preserves molecules without the "
    "damage and diffraction of crystalline ice.",
    "Weighted back-projection (WBP)": "Back-projection after multiplying each projection's Fourier transform by a "
    "ramp |k| to compensate for the over-sampling of low frequencies.",
    "Wiener filter": "A filter W = S/(S+N) that keeps each frequency in proportion to how much of it is signal; used "
    "for denoising and for CTF correction.",
}
