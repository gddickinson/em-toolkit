# Usage guide

## Three ways to run a tool

1. **Web app**: `python run_web.py`, open http://127.0.0.1:8273, pick a tool, read its help, hover the **?** next
   to any parameter, upload a file (or keep the demo data) and press **Run**. Tables download as CSV.
2. **Command line**: `python -m emkit list`, `python -m emkit help TOOL`,
   `python -m emkit run TOOL my_file.mrc -p name=value -o results/`.
3. **Python**:
   ```python
   from emkit import registry, io
   data = io.load_path("image", "my_file.mrc")
   res = registry.get("TOOL").execute(data, {"name": value})
   res.save("results/")      # result.json + PNGs + CSVs
   ```

Without a file every tool runs on its synthetic demo data, and its result then also reports errors against the
known truth. With your own file those truth metrics are simply absent.

## Input files

| kind | what to give | notes |
|---|---|---|
| `image` | one micrograph or image: MRC (`.mrc`, `.map`), TIFF, PNG, JPEG | the first section of a stack is used |
| `stack` | MRC stack (`.mrcs`, `.st`, `.ali`, `.mrc`) or multi-page TIFF | movies (frames), particle stacks, tilt series |
| `volume` | MRC map or multi-page TIFF, (z, y, x) | for `project` |
| `halves` | `.npz` with `half1`, `half2` arrays, or a 2-section TIFF/MRC | for `fsc`; 3-D maps must go in a `.npz` |

The MRC reader (`emkit.io.read_mrc`) handles modes 0, 1, 2, 6 and 12 and skips extended headers; it does not read
the pixel size, so enter it as a parameter. To make an `.npz` of half-maps from MRC files:

```python
import numpy as np
from emkit import io
h1 = io.read_mrc(open("run_half1_class001_unfil.mrc", "rb").read())
h2 = io.read_mrc(open("run_half2_class001_unfil.mrc", "rb").read())
np.savez("halves.npz", half1=h1, half2=h2)
```

Tilt series: order the images from the most negative to the most positive tilt, equally spaced, tilt axis along y
(vertical). Give the first and last tilt angles as parameters. Raw counts (dense objects dark) are converted to
projected density with ln(I0/I); untick `counts` if your series is already density (dense = bright).

## Parameters that matter most

- **Pixel size (A/px)**: every frequency, resolution and size depends on it. Calibrate it (`pixel_calibration`)
  rather than trusting the nominal value; a 2% error moves the estimated defocus by about 4% and every measured
  length by 2%.
- **Voltage, Cs, amplitude contrast** (CTF tools): must match the microscope (e.g. 300 kV, 2.7 mm, 0.07 for cryo;
  0.15-0.3 amplitude contrast for negative stain).
- **Fitting band** (`res_low`, `res_high` in `ctf_estimate`/`ctf_astig`): start at 30-5 A; lower `res_high` towards
  Nyquist only if rings are visible there.
- **B-factor for alignment** (`motion_correct`, `motion_patch`): larger values make alignment robust at very low dose
  per frame but less precise.
- **Dose per frame** (`dose_weight`): in e/A^2, not e/pixel.
- **Particle diameter and "particles are dark"** (picking): diameter sets the filter scale; tick "dark" for cryo-EM,
  untick for negative stain.
- **Number of classes** (`class2d`): a choice, not a result. Try a few values and look at the averages.
- **Mask radius** (`fsc`): masks remove noise around the particle but a tight, sharp mask inflates the FSC.
- **Tilt range and thickness** (tomography): the number of z slices should be a little more than the specimen.

## Worked examples

### Command line: cryo-EM pre-processing of one movie

```bash
python -m emkit run motion_correct movie_0001.mrcs -p pixel=1.06 -o out/mc
python -m emkit run dose_weight movie_0001_aligned.mrcs -p pixel=1.06 -p dose_per_frame=1.2 -o out/dw
python -m emkit run ctf_estimate out_sum.mrc -p pixel=1.06 -p kv=300 -p cs=2.7 -o out/ctf
python -m emkit run pick_dog out_sum.mrc -p pixel=1.06 -p diameter=140 -o out/picks
```

`motion_correct` writes the frame shifts as a CSV table; apply them in Python (below) to save the aligned frames.

### Python: motion correction, CTF and picking in a few lines

```python
import numpy as np
from emkit import io, core_motion, core_ctf, core_particles as cp

movie = io.load_path("stack", "movie_0001.mrcs")
shifts = core_motion.align_frames(movie, pixel=1.06)
aligned, total = core_motion.apply_shifts(movie, shifts)
weighted, _ = core_motion.dose_weighted_sum(aligned, dose_per_frame=1.2, pixel=1.06)

fit = core_ctf.fit_defocus_1d(total, pixel=1.06)
print(f"defocus {fit['df'] / 1e4:.2f} um, fit resolution {fit['fit_res']:.1f} A")

img = cp.prepare(total, pixel=1.06, lowpass_A=20, invert=True, bin_factor=4)
xy, scores, _ = cp.pick_dog(img, diameter_px=140 / (1.06 * 4), threshold=4)
boxes, kept = cp.extract(weighted, xy * 4, box=256)
particles = cp.normalise(boxes, radius=70 / 1.06, invert=True)
io.write_mrc("particles.mrcs", particles, pixel=1.06)
```

### Python: resolution from two half-maps

```python
from emkit import core_fsc, io
h1 = io.read_mrc(open("half1.mrc", "rb").read())
h2 = io.read_mrc(open("half2.mrc", "rb").read())
m = core_fsc.soft_mask(h1.shape, 0.42, 4)
f = core_fsc.fsc(h1 * m, h2 * m, pixel=0.83)
print(core_fsc.crossing(f["k"], f["fsc"], 0.143)[0], "A at FSC = 0.143")
```

### Python: tomogram from a tilt series

```python
import numpy as np
from emkit import io, core_tomo
ts = io.load_path("stack", "tilt_series.st")
ang = np.linspace(-60, 60, len(ts))
dens = core_tomo.to_density(ts)
sol = core_tomo.align_tilt_series(dens, ang)
tomo = core_tomo.sirt(core_tomo.apply_alignment(dens, sol["shifts"]), ang, nz=200, iterations=20, nonneg=True)
io.write_mrc("tomogram.mrc", tomo)
```

Real tilt series are often 4k x 4k: bin them (e.g. `core_fft.bin_image`) before reconstructing with this simple
implementation, which holds the projection matrix in memory.
