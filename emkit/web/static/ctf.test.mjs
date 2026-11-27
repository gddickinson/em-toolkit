// node ctf.test.mjs: the browser CTF matches the Python values (300 kV wavelength, first zero, sign at low k).
import assert from 'node:assert/strict';
import { ctf, firstZero, wavelength } from './ctf.js';

assert.ok(Math.abs(wavelength(300) - 0.01969) < 2e-5);
assert.ok(Math.abs(wavelength(200) - 0.02508) < 2e-5);
assert.ok(ctf(0.01, { df: 15000 }) < 0);
assert.ok(Math.abs(1 / firstZero({ kv: 300, cs: 2.7, df: 15000, amp: 0.07 }) - 17.37) < 0.05);
console.log('ctf ok');
