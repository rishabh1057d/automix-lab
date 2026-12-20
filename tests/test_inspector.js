"use strict";

const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

// Load the browser script without fetching a saved session or drawing a canvas.
const elements = {};
const getElementById = id => elements[id] ??= {
  style: {}, addEventListener() {}, getBoundingClientRect: () => ({ width: 0 })
};
const page = vm.createContext({
  document: { getElementById, addEventListener() {} },
  ResizeObserver: class { observe() {} },
  fetch: () => new Promise(() => {})
});
vm.runInContext(readFileSync(require.resolve("../static/app.js"), "utf8"), page);

const plan = {
  tier: "dj-assisted", strategy: "vocal-handoff", timeline_start: 100, overlap_seconds: 10,
  incoming_cue: 0, incoming_playback_rate: 1, incoming_fade_start: .25, outgoing_end: 110,
  timing_reason: "Allow the final line to finish.", vocal_selection_reason: "Keep the first phrase.",
  effect_ramp_seconds: 2,
  gain_envelope: { entry_seconds: 5, arrival_seconds: 7, arrival_progress: .6, outgoing_hold: .15 }
};

test("delayed entry stays at zero through padding and follows the rendered curve", () => {
  const gains = t => page.deckGains(plan, 100 + t);
  assert.equal(gains(1.5)[0], 1);
  assert.equal(gains(5)[1], 0);
  assert.equal(gains(6)[1], Math.sin(.3 * Math.PI / 2) ** .8);
  assert.equal(gains(7)[1], Math.sin(.6 * Math.PI / 2) ** .8);
  assert.equal(gains(10)[1], 1);
  assert.equal(gains(10)[0], 0);
});

test("a fade with no intermediate arrival still reaches full gain", () => {
  const gain_envelope = { ...plan.gain_envelope, arrival_seconds: 10, arrival_progress: 1 };
  const gains = t => page.deckGains({ ...plan, gain_envelope }, 100 + t);
  assert.equal(gains(7.5)[1], Math.sin(Math.PI / 4) ** .8);
  assert.equal(gains(10)[1], 1);
});

test("plain and saved AutoMix plans retain their own curves", () => {
  const old = { timeline_start: 0, overlap_seconds: 10, incoming_fade_start: .25 };
  assert.equal(page.deckGains(old, 2.5)[1], 0);
  old.handoff = { at_seconds: 5, entry_progress_at_arrival: .8 };
  assert.equal(page.deckGains(old, 5)[1], Math.sin(.8 * Math.PI / 2) ** .8);
  const plain = { tier: "plain-crossfade", timeline_start: 0, overlap_seconds: 6 };
  const [a, b] = page.deckGains(plain, 3);
  assert.ok(Math.abs(a - b) < 1e-9);
});

test("inspector explains the plan and replaces the previous strategy on mode change", () => {
  page.plan = plan;
  vm.runInContext("state.results.automix = { transitions: [plan], tracks: [{}, {}] }", page);
  page.renderInspector();
  assert.equal(elements.tier.textContent, "VOCAL HANDOFF");
  const explanation = elements["transition-explanation"].textContent;
  assert.ok(explanation.includes(plan.timing_reason));
  assert.ok(explanation.includes(plan.vocal_selection_reason));
  assert.match(explanation, /2\.0s/);
  assert.match(elements["inspector-detail"].textContent, /5\.0s/);
  page.plan = { tier: "plain-crossfade", strategy: "plain", incoming_cue: 0, overlap_seconds: 6 };
  vm.runInContext("state.results.automix.transitions[0] = plan", page);
  page.renderInspector();
  assert.equal(elements.tier.textContent, "PLAIN CROSSFADE");
  assert.match(elements["transition-explanation"].textContent, /equal-power fades/);
  assert.doesNotMatch(elements["inspector-detail"].textContent, /Incoming fade/);
});
