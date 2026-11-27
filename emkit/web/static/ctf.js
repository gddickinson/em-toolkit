// CTF model in the browser (same formulas as emkit/core_ctf.py) for the live CTF lab. No DOM access: tested in node.
export function wavelength(kv) {
  const v = kv * 1e3;
  return 12.2643247 / Math.sqrt(v * (1 + 0.978466e-6 * v));
}

// chi(k): phase aberration incl. amplitude-contrast phase; df in A (positive = underfocus), Cs in mm, k in 1/A.
export function chi(k, { kv = 300, cs = 2.7, df = 15000, amp = 0.07, phase = 0 } = {}) {
  const lam = wavelength(kv);
  return Math.PI * lam * df * k * k - 0.5 * Math.PI * cs * 1e7 * lam ** 3 * k ** 4 + Math.asin(amp) + phase;
}

export function ctf(k, p = {}) {
  return -Math.sin(chi(k, p)) * Math.exp(-(p.bfactor || 0) * k * k / 4);
}

// First CTF zero (1/A) found by scanning; NaN if none below kmax.
export function firstZero(p, kmax = 1) {
  let prev = Math.sin(chi(kmax / 20000, p));
  for (let i = 2; i <= 20000; i++) {
    const k = kmax * i / 20000, c = Math.sin(chi(k, p));
    if (Math.sign(c) !== Math.sign(prev)) return k;
    prev = c;
  }
  return NaN;
}
