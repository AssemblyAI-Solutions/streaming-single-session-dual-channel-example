import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decideSource } from '../public/decide-source.js';

const base = { micProb: 0, sysProb: 0, currentChannel: null, stickiness: 0.15 };

test('both inactive → silent', () => {
  assert.equal(decideSource({ ...base, micActive: false, sysActive: false }), 'silent');
});

test('only mic active → mic', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: false, micProb: 0.9 }),
    'mic'
  );
});

test('only system active → system', () => {
  assert.equal(
    decideSource({ ...base, micActive: false, sysActive: true, sysProb: 0.9 }),
    'system'
  );
});

test('both active, no prior channel: picks higher prob (mic wins)', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.8, sysProb: 0.5 }),
    'mic'
  );
});

test('both active, no prior channel: picks higher prob (sys wins)', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.4, sysProb: 0.9 }),
    'system'
  );
});

test('both active, no prior channel, equal probs: ties to mic', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.7, sysProb: 0.7 }),
    'mic'
  );
});

test('hysteresis: stays on mic when sys is barely higher (within stickiness)', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.6, sysProb: 0.7, currentChannel: 'mic' }),
    'mic'
  );
});

test('hysteresis: switches mic → sys when sys is clearly higher', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.5, sysProb: 0.7, currentChannel: 'mic' }),
    'system'
  );
});

test('hysteresis: stays on sys when mic is barely higher (within stickiness)', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.7, sysProb: 0.6, currentChannel: 'system' }),
    'system'
  );
});

test('hysteresis: switches sys → mic when mic is clearly higher', () => {
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.8, sysProb: 0.5, currentChannel: 'system' }),
    'mic'
  );
});

test('hysteresis: exact stickiness boundary does NOT trigger switch (strict greater-than)', () => {
  // sys is exactly stickiness higher than mic — must NOT switch.
  assert.equal(
    decideSource({ ...base, micActive: true, sysActive: true, micProb: 0.5, sysProb: 0.65, currentChannel: 'mic' }),
    'mic'
  );
});

test('transition mic-only → sys-only routes immediately (no stickiness applied when only one is active)', () => {
  // Even though we were on mic, mic going inactive means we route to sys.
  assert.equal(
    decideSource({ ...base, micActive: false, sysActive: true, micProb: 0, sysProb: 0.9, currentChannel: 'mic' }),
    'system'
  );
});
