// CTF lab: move the sliders and watch the Thon rings (2-D CTF^2) and the 1-D CTF change live. Runs in the browser,
// so it also works on the static demo site.
import { $, app, esc, route, slider } from './core.js';
import { ctf, firstZero, wavelength } from './ctf.js';
import { plotSvg } from './plot.js';

const P = { kv: 300, cs: 2.7, dfum: 1.5, amp: 0.07, bfactor: 80, phaseDeg: 0, pixel: 1.0 };

function params() {
  return { kv: P.kv, cs: P.cs, df: P.dfum * 1e4, amp: P.amp, bfactor: P.bfactor, phase: P.phaseDeg * Math.PI / 180 };
}

function draw2d(canvas) {
  const n = canvas.width, g = canvas.getContext('2d'), img = g.createImageData(n, n), p = params();
  const kmax = 0.5 / P.pixel;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const k = Math.hypot(x - n / 2, y - n / 2) / (n / 2) * kmax;
      const v = k > kmax ? 0 : ctf(k, p) ** 2;
      const i = 4 * (y * n + x), c = Math.round(255 * v);
      img.data[i] = c; img.data[i + 1] = c; img.data[i + 2] = c; img.data[i + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
}

function draw1d(host) {
  const p = params(), kmax = 0.5 / P.pixel, xs = [], y0 = [], y1 = [], env = [];
  for (let i = 0; i <= 500; i++) {
    const k = kmax * i / 500;
    xs.push(k); y0.push(ctf(k, { ...p, bfactor: 0 })); y1.push(ctf(k, p)); env.push(Math.exp(-p.bfactor * k * k / 4));
  }
  host.innerHTML = plotSvg({ title: 'CTF', xlabel: 'spatial frequency (1/A)', ylabel: 'contrast transfer', series: [
    { name: 'CTF (no envelope)', x: xs, y: y0, kind: 'line', width: 1.2 },
    { name: 'CTF x envelope', x: xs, y: y1, kind: 'line' },
    { name: 'envelope', x: xs, y: env, kind: 'line', dash: true, width: 1 }] });
}

function facts(host) {
  const p = params(), z = firstZero(p, 0.5 / P.pixel);
  host.innerHTML = `<div class="tiles">
    <div class="tile"><b>${wavelength(P.kv).toFixed(5)}<small>A</small></b><span>electron wavelength</span></div>
    <div class="tile"><b>${isFinite(z) ? (1 / z).toFixed(1) : '—'}<small>A</small></b><span>first CTF zero</span></div>
    <div class="tile"><b>${(2 * P.pixel).toFixed(2)}<small>A</small></b><span>Nyquist (2 x pixel)</span></div></div>`;
}

route('ctflab', () => {
  app().innerHTML = `<p class="kicker">Interactive · runs in your browser</p><h1>CTF lab</h1>
    <p class="lead">Why are cryo-EM images taken out of focus, and what does that cost? Move the sliders and watch the
      contrast transfer function change.</p>
    <div class="side"><div class="panel" id="ctl"></div>
      <div><div id="facts"></div>
        <div class="rgrid"><figure><h3>CTF<sup>2</sup> in 2-D (the Thon rings)</h3>
          <div class="imgwrap"><canvas id="c2d" width="256" height="256" style="width:100%;image-rendering:auto"></canvas></div>
          <figcaption>Centre = zero frequency, edge = Nyquist. Dark rings are CTF zeros: frequencies this image does not record.</figcaption></figure>
        <figure><h3>CTF along one direction</h3><div id="c1d"></div></figure></div></div></div>
    <div class="callout a md"><p><b>Things to try.</b> Increase the defocus: the first zero moves to lower resolution and the
      rings crowd together, while low-resolution contrast (what lets you see particles) grows. Set the defocus near 0.2 um:
      almost no contrast at low frequency, which is why in-focus cryo-EM images look empty. Add a 90 deg phase shift
      (a phase plate): strong contrast even close to focus. Raise the B-factor: high-resolution transfer fades,
      as with drift, thick ice or charging. Lower the voltage: longer wavelength, rings spaced differently.</p></div>`;
  const ctl = $('#ctl');
  const update = () => { draw2d($('#c2d')); draw1d($('#c1d')); facts($('#facts')); };
  const add = (id, label, min, max, step, unit, key, fmt) => slider(ctl, { id, label, min, max, step, value: P[key], unit, fmt },
    v => { P[key] = v; update(); });
  ctl.insertAdjacentHTML('beforeend', `<div class="ctl"><label for="kv">Voltage</label><select id="kv">${
    [80, 120, 200, 300].map(v => `<option${v === P.kv ? ' selected' : ''}>${esc(v)}</option>`).join('')}</select></div>`);
  $('#kv').addEventListener('input', e => { P.kv = +e.target.value; update(); });
  add('df', 'Defocus (underfocus)', 0.1, 5, 0.05, ' um', 'dfum', v => v.toFixed(2));
  add('cs', 'Spherical aberration Cs', 0, 5, 0.1, ' mm', 'cs', v => v.toFixed(1));
  add('amp', 'Amplitude contrast', 0, 0.3, 0.01, '', 'amp', v => v.toFixed(2));
  add('b', 'B-factor (envelope)', 0, 400, 5, ' A^2', 'bfactor', v => v);
  add('ph', 'Phase-plate shift', 0, 180, 5, ' deg', 'phaseDeg', v => v);
  add('px', 'Pixel size', 0.5, 4, 0.05, ' A', 'pixel', v => v.toFixed(2));
  update();
});
