"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

function client() {
  const elements = new Map();
  const node = () => ({
    style: {}, dataset: {}, classList: { add() {}, remove() {}, toggle() {} },
    setAttribute() {}, querySelector() { return node(); }, getContext() { return {}; },
    appendChild() {}, children: [], textContent: "", firstChild: { textContent: "" },
  });
  const context = vm.createContext({
    document: {
      getElementById(id) { if (!elements.has(id)) elements.set(id, node()); return elements.get(id); },
      createElement: node, querySelector() { return null; },
    },
    window: { addEventListener() {} }, console, setInterval, clearInterval, setTimeout, clearTimeout,
    Uint8Array, Int16Array, DataView, ArrayBuffer, Date, Math, Set,
    location: { protocol: "http:", host: "localhost:8000" },
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), context);
  vm.runInContext(`
    var generated = [];
    ctx = {
      currentTime: 1, destination: {},
      createBuffer(channels, length, rate) { return { duration: length / rate, getChannelData() { return new Float32Array(length); } }; },
      createBufferSource() { const source = { connect() {}, start(t) { this.startTime = t; }, stop() { this.stopped = true; } }; generated.push(source); return source; },
    };
  `, context);
  return { context, run: (code) => vm.runInContext(code, context) };
}

function audio(turn, sequence) {
  const buffer = new ArrayBuffer(9 + 480 * 2);
  const view = new DataView(buffer);
  view.setUint8(0, 0x10);
  view.setUint32(1, turn, true);
  view.setUint32(5, sequence, true);
  return buffer;
}

test("duplicate audio packets cannot create a second voice", () => {
  const c = client();
  c.context.packet = audio(1, 0);
  c.run("onAudio(packet); onAudio(packet)");
  assert.equal(c.run("generated.length"), 1);
});

test("a new response stops old audio and ignores late old chunks", () => {
  const c = client();
  c.context.packet = audio(1, 0); c.run("onAudio(packet)");
  c.context.packet = audio(2, 0); c.run("onAudio(packet)");
  c.context.packet = audio(1, 1); c.run("onAudio(packet)");
  assert.equal(c.run("generated.length"), 2);
  assert.equal(c.run("generated[0].stopped"), true);
  assert.equal(c.run("play.sources.size"), 1);
});

test("interrupted responses cannot play late packets", () => {
  const c = client();
  c.context.packet = audio(1, 0); c.run("onAudio(packet); stopPlayback(1)");
  c.context.packet = audio(1, 1); c.run("onAudio(packet)");
  assert.equal(c.run("play.sources.size"), 0);
  assert.equal(c.run("generated.length"), 1);
});

test("chunks of one response are scheduled consecutively", () => {
  const c = client();
  c.context.packet = audio(1, 0); c.run("onAudio(packet)");
  c.context.packet = audio(1, 1); c.run("onAudio(packet)");
  assert.ok(c.run("generated[1].startTime >= generated[0].startTime + 480 / ttsRate"));
});

test("an old false-interruption resume cannot replace a newer completed answer", () => {
  const c = client();
  c.context.packet = audio(1, 0); c.run("onAudio(packet); stopPlayback(1)");
  c.context.packet = audio(2, 0); c.run("onAudio(packet); silenceAll(); resumePlayback(1)");
  assert.equal(c.run("generated.length"), 2);
});
