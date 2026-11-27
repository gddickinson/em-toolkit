"""3-D phantoms and their 2-D projections (seeded, with exact ground truth).

- `ring_complex()`: a made-up 'ring complex' built only from uniform spheres (a 7-membered ring, a 3-sphere stalk
  and an off-axis knob), so its projection in any direction is known analytically.
- `pseudo_atoms()`: many small Gaussian 'atoms' inside an ellipsoid: a map with detail at all resolutions (for FSC).
- `euler_matrix()`, `rotate_volume()`, `project()`: ZYZ Euler rotations (rot, tilt, psi, as in RELION) and
  projection along z. `analytic_projection()` projects sphere lists exactly (2 rho sqrt(R^2 - d^2)).
Volumes are (z, y, x) arrays; sphere centres are (x, y, z) in pixels relative to the volume centre.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def euler_matrix(rot: float, tilt: float, psi: float) -> np.ndarray:
    """3x3 rotation for ZYZ Euler angles in degrees (rotate about z by rot, about y by tilt, about z by psi)."""
    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    a, b, g = np.deg2rad([rot, tilt, psi])
    return rz(g) @ ry(b) @ rz(a)


def ring_complex_spheres(n_ring=7, ring_radius=13.0, sphere_r=5.0, scale=1.0):
    """List of (x, y, z, radius, density) spheres describing the ring complex (pixel units, centred)."""
    s = []
    for i in range(n_ring):
        a = 2 * np.pi * i / n_ring
        s.append((ring_radius * np.cos(a), ring_radius * np.sin(a), 4.0, sphere_r, 1.0))
    for z in (-3.0, -10.0, -17.0):  # stalk below the ring
        s.append((0.0, 0.0, z, 4.0, 1.0))
    s.append((9.0, 0.0, -12.0, 4.5, 1.0))  # off-axis knob: breaks the symmetry so views are distinguishable
    return [(x * scale, y * scale, z * scale, r * scale, d) for x, y, z, r, d in s]


def spheres_volume(spheres, n=64, supersample=2) -> np.ndarray:
    """Voxelise spheres into an n^3 volume (each voxel = fraction inside, by supersampling)."""
    m = n * supersample
    c = (np.arange(m) + 0.5) / supersample - n / 2
    vol = np.zeros((m, m, m), np.float32)
    zz, yy, xx = np.meshgrid(c, c, c, indexing="ij")
    for x, y, z, r, d in spheres:
        sl = tuple(slice(max(0, int((q - r + n / 2) * supersample) - 1), min(m, int((q + r + n / 2) * supersample) + 2))
                   for q in (z, y, x))
        inside = (xx[sl] - x) ** 2 + (yy[sl] - y) ** 2 + (zz[sl] - z) ** 2 <= r * r
        vol[sl] += d * inside
    if supersample > 1:
        vol = vol.reshape(n, supersample, n, supersample, n, supersample).mean(axis=(1, 3, 5))
    return vol


def ring_complex(n=64, scale=1.0) -> tuple[np.ndarray, list]:
    """(volume, spheres) for the ring complex in an n^3 box."""
    sp = ring_complex_spheres(scale=scale)
    return spheres_volume(sp, n), sp


def dimer_spheres(scale=1.0):
    """A second, smaller species (two touching spheres): used to make 'heterogeneous' samples."""
    return [(-6.0 * scale, 0.0, 0.0, 6.0 * scale, 1.0), (6.0 * scale, 0.0, 0.0, 6.0 * scale, 1.0)]


def pseudo_atoms(n=64, n_atoms=1500, radii=(22, 18, 15), sigma=0.8, seed=0) -> np.ndarray:
    """Gaussian pseudo-atoms (sigma px) placed at random inside an ellipsoid: a map with fine detail."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_atoms:
        p = rng.uniform(-1, 1, size=(n_atoms, 3))
        pts.extend(p[(p ** 2).sum(1) <= 1])
    p = np.array(pts[:n_atoms]) * np.array(radii) + n / 2
    vol = np.zeros((n, n, n))
    # trilinear splatting keeps sub-voxel positions
    i0 = np.floor(p).astype(int)
    f = p - i0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                     * (f[:, 2] if dz else 1 - f[:, 2]))
                np.add.at(vol, (i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx), w)
    return ndi.gaussian_filter(vol, sigma).astype(np.float32)


def rotate_volume(vol: np.ndarray, matrix: np.ndarray, order: int = 1) -> np.ndarray:
    """Rotate the object by `matrix` (acting on x, y, z) about the box centre: out(r) = vol(R^T r)."""
    p = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])  # (x,y,z) <-> (z,y,x)
    m = p @ matrix.T @ p
    c = (np.array(vol.shape) - 1) / 2.0
    return ndi.affine_transform(vol, m, offset=c - m @ c, order=order, mode="constant")


def project(vol: np.ndarray, rot=0.0, tilt=0.0, psi=0.0) -> np.ndarray:
    """2-D projection (sum along the beam, z) of the volume after rotating it by Euler angles (degrees)."""
    if vol.ndim != 3:
        raise ValueError("projection needs a 3-D volume (z, y, x)")
    return rotate_volume(vol, euler_matrix(rot, tilt, psi)).sum(axis=0)


def analytic_projection(spheres, shape, matrix: np.ndarray, supersample=2) -> np.ndarray:
    """Exact projection of uniform spheres after rotation (projected chord length 2 sqrt(R^2 - d^2) x density)."""
    h, w = shape
    ys = (np.arange(h * supersample) + 0.5) / supersample - h / 2
    xs = (np.arange(w * supersample) + 0.5) / supersample - w / 2
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    out = np.zeros_like(yy)
    for x, y, z, r, d in spheres:
        cx, cy, _ = matrix @ np.array([x, y, z])
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        out += d * 2 * np.sqrt(np.clip(r * r - d2, 0, None))
    if supersample > 1:
        out = out.reshape(h, supersample, w, supersample).mean(axis=(1, 3))
    return out


def view_library(n_views=12, size=64, scale=1.0, seed=0, spheres=None):
    """Projections of a sphere model at random orientations (uniform on the sphere): (images, euler angles)."""
    rng = np.random.default_rng(seed)
    sp = spheres or ring_complex_spheres(scale=scale)
    imgs, angs = [], []
    for _ in range(n_views):
        rot, psi = rng.uniform(0, 360, 2)
        tilt = np.rad2deg(np.arccos(rng.uniform(-1, 1)))
        imgs.append(analytic_projection(sp, (size, size), euler_matrix(rot, tilt, psi), supersample=1))
        angs.append((rot, tilt, psi))
    return imgs, angs


CLASS_VIEWS = [("ring complex, top view", "ring", (0.0, 0.0, 0.0)),
               ("ring complex, side view", "ring", (0.0, 90.0, 0.0)),
               ("ring complex, tilted view", "ring", (0.0, 50.0, 0.0)),
               ("dimer (second species)", "dimer", (0.0, 90.0, 0.0))]


def class_views(box=48, scale=0.7, n_classes=4):
    """Noise-free 2-D views used as the true classes (blurred slightly, as after CTF correction and low-pass)."""
    out = []
    for _, kind, ang in CLASS_VIEWS[:n_classes]:
        sp = ring_complex_spheres(scale=scale) if kind == "ring" else dimer_spheres(scale)
        out.append(ndi.gaussian_filter(analytic_projection(sp, (box, box), euler_matrix(*ang)), 1.0))
    return np.array(out)


def particle_stack(n=400, box=48, n_classes=4, snr=0.1, max_shift=2.0, seed=0):
    """Particle images of `n_classes` views with random in-plane rotation, small shifts and Gaussian noise at the
    given SNR (signal variance inside the particle / noise variance). Returns dict(stack, labels, views, angles)."""
    rng = np.random.default_rng(seed)
    views = class_views(box, n_classes=n_classes)
    yy, xx = np.indices((box, box)) - (box - 1) / 2
    inside = np.hypot(yy, xx) < 0.4 * box
    sig_var = np.mean([v[inside].var() for v in views])
    noise_sd = np.sqrt(sig_var / snr)
    labels = rng.integers(0, n_classes, n)
    angles = rng.uniform(0, 360, n)
    stack = np.empty((n, box, box), np.float32)
    for i in range(n):
        im = ndi.rotate(views[labels[i]], angles[i], reshape=False, order=1)
        im = ndi.shift(im, rng.uniform(-max_shift, max_shift, 2), order=1)
        stack[i] = im + rng.normal(0, noise_sd, (box, box))
    return {"stack": stack, "labels": labels, "views": views, "angles": angles, "snr": snr}
