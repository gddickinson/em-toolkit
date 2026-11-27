// Faint Thon rings: concentric rings spaced like CTF zeros (radius ~ sqrt(n)) that slowly 'breathe' as if the
// defocus were drifting. Cheap (redrawn ~8 times a second) and off under prefers-reduced-motion.
export function background(canvas) {
  if (!canvas || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const g = canvas.getContext('2d');
  const fit = () => { canvas.width = innerWidth; canvas.height = innerHeight; };
  fit(); addEventListener('resize', fit);
  const css = getComputedStyle(document.documentElement);
  const cols = ['--accent', '--accent2'].map(v => css.getPropertyValue(v).trim() || '#ffd23f');
  let last = 0;
  const tick = t => {
    requestAnimationFrame(tick);
    if (document.hidden || t - last < 120) return;
    last = t;
    const w = canvas.width, h = canvas.height;
    g.clearRect(0, 0, w, h);
    const cx = w * 0.82, cy = h * 0.18, scale = Math.max(w, h) * (0.085 + 0.012 * Math.sin(t / 5200));
    for (let n = 1; n < 40; n++) {
      const r = scale * Math.sqrt(n);
      g.globalAlpha = 0.11 * Math.exp(-n / 18);
      g.strokeStyle = cols[n % 2];
      g.lineWidth = 1.4;
      g.beginPath(); g.arc(cx, cy, r, 0, 6.283); g.stroke();
    }
    g.globalAlpha = 1;
  };
  requestAnimationFrame(tick);
}
