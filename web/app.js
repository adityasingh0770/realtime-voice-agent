// Browser client: streams mic (16 kHz PCM) + camera (JPEG) to the server over one WebSocket,
// plays streamed TTS audio gap-free, and stops playback instantly on an "interrupt" message.
"use strict";

const AUDIO_IN = 0x01, VIDEO_IN = 0x02, AUDIO_OUT = 0x10;
const $ = (id) => document.getElementById(id);

let ws = null, ctx = null, stream = null, captureNode = null, videoTimer = null;
let ttsRate = 24000, retry = 500, pingTimer = null;
let starting = false, reconnectTimer = null, replaced = false;
const canvas = document.createElement("canvas");

// ---------------------------------------------------------------- playback
const play = {
  sources: new Set(), items: [], nextTime: 0, turn: null, turnStart: 0, playing: false,
  cancelledUpTo: 0, resumable: null,
  lastSequence: -1,
};

function onAudio(buf) {
  if (!ctx || buf.byteLength < 11 || (buf.byteLength - 9) % 2) return;
  const dv = new DataView(buf);
  const turn = dv.getUint32(1, true);
  const sequence = dv.getUint32(5, true);
  if (turn <= play.cancelledUpTo) return;           // audio from an interrupted turn
  if (play.turn !== null && turn < play.turn) return; // a late chunk of an older answer: never over a newer one
  if (play.turn === turn && sequence <= play.lastSequence) return;
  const pcm = new Int16Array(buf.slice(9));         // copy: offset 9 is not 2-byte aligned
  const ab = ctx.createBuffer(1, pcm.length, ttsRate);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;

  if (play.turn !== turn) {
    silenceAll();                       // never two answers at once: the newer one wins
    play.resumable = null;
    play.lastSequence = -1;
    play.turn = turn; play.nextTime = 0; play.items = []; play.turnStart = ctx.currentTime + 0.015;
  }
  play.lastSequence = sequence;
  schedule(ab, turn);
}

function schedule(ab, turn) {
  const now = ctx.currentTime;
  const start = Math.max(now + 0.015, play.nextTime);   // 15 ms safety margin, then back-to-back
  const src = ctx.createBufferSource();
  src.buffer = ab;
  src.connect(ctx.destination);
  src.start(start);
  play.nextTime = start + ab.duration;
  play.sources.add(src);
  play.items.push({ ab, start });
  if (!play.playing) {
    play.playing = true;
    send({ type: "playback_started", turn_id: turn });
    setPill("speaking");
  }
  src.onended = () => {
    play.sources.delete(src);
    if (play.sources.size === 0 && play.playing) {
      play.playing = false;
      send({ type: "playback_ended", turn_id: turn });
    }
  };
}

function silenceAll() {
  for (const s of play.sources) { s.onended = null; try { s.stop(); } catch (_) {} }
  play.sources.clear();
  play.playing = false;
}

function stopPlayback(turnId) {
  const now = ctx.currentTime;
  const played = play.playing ? Math.max(0, (now - play.turnStart) * 1000) : 0;
  // keep what was not heard yet: if the "interruption" was only a cough, the server says resume
  const rest = play.items.filter((it) => it.start + it.ab.duration > now).map((it) => it.ab);
  play.resumable = rest.length ? { turn: turnId ?? play.turn, bufs: rest } : null;
  play.items = [];
  for (const s of play.sources) { s.onended = null; try { s.stop(); } catch (_) {} }
  play.sources.clear();
  play.nextTime = 0;
  play.playing = false;
  play.cancelledUpTo = Math.max(play.cancelledUpTo, turnId ?? play.turn ?? 0);
  send({ type: "playback_stopped", turn_id: turnId, played_ms: Math.round(played) });
  markInterrupted(turnId);
}

function resumePlayback(turnId) {
  const r = play.resumable;
  play.resumable = null;
  if (!r || r.turn !== turnId || play.playing || play.turn !== turnId) return;
  play.turn = turnId; play.nextTime = 0; play.turnStart = ctx.currentTime + 0.015;
  for (const ab of r.bufs) schedule(ab, turnId);
  const el = document.querySelector(`.msg.agent[data-turn="${turnId}"]`);
  if (el) { el.classList.remove("cut"); el.firstChild.textContent = el.firstChild.textContent.replace(" …(interrupted)", ""); }
}

// ---------------------------------------------------------------- transport
function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }

function sendBinary(kind, payload) {
  if (!ws || ws.readyState !== 1) return false;
  const b = new Uint8Array(payload.byteLength + 1);
  b[0] = kind;
  b.set(new Uint8Array(payload), 1);
  ws.send(b);
  return true;
}

function connect() {
  // Exactly one socket per page: close any previous one and ignore events from stale sockets,
  // otherwise two server sessions would both answer and the user hears two voices.
  clearTimeout(reconnectTimer);
  if (ws) { const old = ws; ws = null; old.onclose = old.onmessage = null; try { old.close(); } catch (_) {} }
  const sock = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws = sock;
  sock.binaryType = "arraybuffer";
  sock.onopen = () => {
    if (sock !== ws) return;
    retry = 500; $("conn").textContent = "connected"; $("conn").className = "badge on";
    captureVideoFrame();
  };
  sock.onclose = (ev) => {
    if (sock !== ws) return;
    ws = null;
    if (ev.code === 4000 || replaced) return;   // another tab took over: do not fight it
    $("conn").textContent = stream ? "reconnecting…" : "disconnected"; $("conn").className = "badge off";
    if (stream) reconnectTimer = setTimeout(connect, (retry = Math.min(retry * 2, 8000)));
  };
  sock.onmessage = (ev) => {
    if (sock !== ws) return;
    if (typeof ev.data !== "string") {
      if (new Uint8Array(ev.data, 0, 1)[0] === AUDIO_OUT) onAudio(ev.data);
      return;
    }
    handle(JSON.parse(ev.data));
  };
}

// ---------------------------------------------------------------- server messages
const turns = [];   // turn_metrics records for this session
let agentEl = null;

function handle(m) {
  switch (m.type) {
    case "hello":   // new server session: its turn numbers start again from 1
      if (ctx) silenceAll();
      play.turn = null; play.cancelledUpTo = 0; play.resumable = null; play.items = []; play.nextTime = 0; play.lastSequence = -1;
      ttsRate = m.config.tts_sample_rate;
      $("providers").textContent = `${m.config.providers} · ${m.llm_model}`;
      $("providers").className = "badge on";
      $("visionMode").value = m.config.vision_mode;
      break;
    case "state": setPill(m.state); break;
    case "replaced":   // the agent was opened in another tab/window: only one may speak
      replaced = true;
      stop();
      $("conn").textContent = "open in another tab"; $("conn").className = "badge off";
      addMsg("agent", "This session moved to another tab or window. Click Start to use it here.");
      break;
    case "vad": $("vadBar").style.width = `${Math.round(m.p * 100)}%`;
      $("vadBar").parentElement.setAttribute("aria-valuenow", Math.round(m.p * 100));
      $("vadBar").style.background = m.speech ? "var(--amber)" : "var(--brand)"; break;
    case "vision_context":
      $("visionNotice").textContent = m.message;
      $("visionNotice").dataset.status = m.status;
      if (m.thumb && m.status === "ready") {
        $("seeImg").src = `data:image/jpeg;base64,${m.thumb}`;
        $("seeBubble").hidden = !stream;
      } else { $("seeBubble").hidden = true; }
      break;
    case "transcript": $("interim").textContent = m.text; break;
    case "user_turn":
      $("interim").textContent = "";
      addMsg("user", m.text);
      agentEl = addMsg("agent", "");
      agentEl.dataset.turn = m.turn_id;
      agentEl.classList.add("pending");
      break;
    case "assistant_delta":
      if (agentEl && agentEl.dataset.turn == m.turn_id) {
        agentEl.classList.remove("pending");
        agentEl.firstChild.textContent += m.delta;
      }
      scrollLog();
      break;
    case "interrupt": stopPlayback(m.turn_id); break;
    case "resume": resumePlayback(m.turn_id); break;
    case "turn_continued": {   // we ended the user's turn too early: drop that exchange, it gets re-sent merged
      const a = document.querySelector(`.msg.agent[data-turn="${m.turn_id}"]`);
      if (a) { const u = a.previousElementSibling; if (u && u.classList.contains("user")) u.remove(); a.remove(); }
      play.resumable = null;
      break;
    }
    case "pong": $("rtt").textContent = `RTT ${Math.round(performance.now() - m.client_ts)} ms`; break;
    case "turn_metrics": onTurnMetrics(m); break;
    case "bargein_metrics":
      $("bargein").innerHTML = `detect <b>${m.detect_ms} ms</b> · server cancel <b>${m.server_cancel_ms} ms</b>` +
        ` · client stopped <b>${m.client_stop_ms} ms</b> after detection`;
      break;
    case "keyframe": addKeyframe(m); break;
    case "vision_stats":
      $("vsIn").textContent = m.frames_in;
      $("vsKept").textContent = m.keyframes;
      $("vsSaved").textContent = `${(100 * (1 - m.keep_ratio)).toFixed(1)}%`;
      $("vsMs").textContent = m.avg_feature_ms.toFixed(2);
      break;
    case "error": $("visionNotice").textContent = m.message;
      $("visionNotice").dataset.status = "error"; break;
  }
}

function onTurnMetrics(m) {
  turns.push(m);
  if (m.ttfab_ms != null) {
    $("lastTtfab").textContent = Math.round(m.ttfab_ms);
    $("lastTtfab").parentElement.classList.toggle("good", m.ttfab_ms < 500);
  }
  const vals = turns.map((t) => t.ttfab_ms).filter((v) => v != null).sort((a, b) => a - b);
  const q = (p) => vals[Math.min(vals.length - 1, Math.floor(p * (vals.length - 1) + 0.5))];
  if (vals.length) {
    $("p50").textContent = Math.round(q(0.5));
    $("p95").textContent = Math.round(q(0.95));
    $("under").textContent = `${Math.round(100 * vals.filter((v) => v < 500).length / vals.length)}%`;
  }
  // breakdown bar: where the time between end-of-speech and first audio went
  const total = Math.max(1, m.ttfab_ms || 1);
  const head = m.llm_start_vs_speech_end_ms;  // negative when the LLM started speculatively
  const segs = [
    ["ep", Math.max(0, (m.endpoint_wait_ms || 0) - (m.asr_finalize_ms || 0)), "endpoint"],
    ["asr", m.asr_finalize_ms || 0, "asr"],
    ["llm", m.llm_ttft_ms || 0, "llm"],
    ["tts", m.tts_ttfb_ms || 0, "tts"],
  ];
  const sum = segs.reduce((a, s) => a + s[1], 0) || 1;
  $("breakdown").innerHTML = segs.filter((s) => s[1] > 0).map(([k, v, l]) =>
    `<div class="seg-${k}" style="width:${(100 * v / sum).toFixed(1)}%" title="${l}: ${v} ms">${Math.round(v)}</div>`).join("");
  const meta = document.querySelector(`.msg.agent[data-turn="${m.turn_id}"] .meta`);
  if (meta) meta.textContent = `TTFAB ${m.ttfab_ms} ms · LLM ${m.llm_ttft_ms} ms · TTS ${m.tts_ttfb_ms} ms` +
    `${m.speculative_hit ? " · speculative ✓" : ""}${head != null && head < 0 ? ` (LLM started ${-Math.round(head)} ms before end of speech)` : ""}` +
    ` · ${m.images} img${m.prompt_tokens ? ` · ${m.prompt_tokens} prompt tok` : ""}` +
    `${m.llm_model ? ` · ${m.llm_model}` : ""}${m.degraded ? ` · ${m.degraded.replace("_", " ")}` : ""}`;
  void total;
}

function markInterrupted(turnId) {
  const el = document.querySelector(`.msg.agent[data-turn="${turnId}"]`);
  if (el) { el.classList.add("cut"); el.firstChild.textContent += " …(interrupted)"; }
}

// ---------------------------------------------------------------- UI helpers
const STATE_LABEL = { idle: "Ready", listening: "Listening", user_speaking: "You're speaking",
  thinking: "Thinking", speaking: "Speaking" };
function setPill(state) { const p = $("statePill"); p.textContent = STATE_LABEL[state] || state; p.className = `pill ${state}`; }

let timerInt = null, timerStart = 0;
function setRunning(on) {
  const b = $("startBtn");
  b.classList.toggle("running", on);
  b.querySelector(".rec-label").textContent = on ? "End Conversation" : "Start Conversation";
  b.setAttribute("aria-label", on ? "End conversation" : "Start conversation");
  $("stage").classList.toggle("live", on);
  $("timer").hidden = !on;
  clearInterval(timerInt);
  if (on) {
    timerStart = Date.now(); $("timerText").textContent = "00:00";
    timerInt = setInterval(() => {
      const t = Math.floor((Date.now() - timerStart) / 1000);
      $("timerText").textContent = `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
    }, 1000);
  } else {
    $("seeBubble").hidden = true;
    $("visionNotice").textContent = "Start a conversation to share your camera and microphone.";
  }
}
function scrollLog() { $("log").scrollTop = $("log").scrollHeight; }
function addMsg(who, text) {
  const empty = $("logEmpty");
  if (empty) empty.remove();
  const el = document.createElement("div");
  el.className = `msg ${who}`;
  el.appendChild(document.createTextNode(text));
  const meta = document.createElement("span");
  meta.className = "meta";
  el.appendChild(meta);
  $("log").appendChild(el);
  scrollLog();
  return el;
}
function addKeyframe(k) {
  const d = document.createElement("div");
  d.className = "kf";
  const none = document.querySelector(".kf-empty");
  if (none) none.remove();
  d.innerHTML = `<img src="data:image/jpeg;base64,${k.thumb}"/>#${k.id} ${k.reason}`;
  const box = $("keyframes");
  box.prepend(d);
  box.scrollLeft = 0;   // newest first, keep it in view
  while (box.children.length > 8) box.lastChild.remove();
}

// ---------------------------------------------------------------- capture
async function start() {
  if (starting || stream) return;      // a second click while starting must not start a second agent
  starting = true; replaced = false;
  $("startBtn").disabled = true;
  try { await startInner(); }
  catch (e) { stop(); throw e; }
  finally { starting = false; $("startBtn").disabled = false; }
}

async function startInner() {
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    video: { width: { ideal: 640 }, height: { ideal: 480 } },
  });
  $("video").srcObject = stream;
  $("video").onloadeddata = captureVideoFrame;
  ctx = new AudioContext({ latencyHint: "interactive" });
  await ctx.resume();
  await ctx.audioWorklet.addModule("/static/capture-worklet.js");
  const src = ctx.createMediaStreamSource(stream);
  captureNode = new AudioWorkletNode(ctx, "capture-processor");
  captureNode.port.onmessage = (e) => sendBinary(AUDIO_IN, e.data);
  src.connect(captureNode);   // not connected to destination: we never play the mic back
  connect();
  startVideo();
  pingTimer = setInterval(() => send({ type: "ping", client_ts: performance.now() }), 2000);
  setRunning(true);
  setPill("listening");
  $("visionNotice").textContent = "Camera is on. Show your hand or an object and ask a question.";
  $("visionNotice").dataset.status = "ready";
}

function captureVideoFrame() {
  const video = $("video"), socket = ws, activeStream = stream;
  if (!socket || socket.readyState !== 1 || !activeStream || !video.videoWidth) return;
  if (socket.bufferedAmount > 256 * 1024) return;
  canvas.width = 640; canvas.height = Math.round(640 * video.videoHeight / video.videoWidth);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(async (blob) => {
    if (!blob) return;
    const data = await blob.arrayBuffer();
    if (ws === socket && stream === activeStream) sendBinary(VIDEO_IN, data);
  }, "image/jpeg", 0.85);
}

function startVideo() {
  clearInterval(videoTimer);
  const fps = Number($("fps").value);
  videoTimer = setInterval(captureVideoFrame, 1000 / fps);
  captureVideoFrame();
}

function stop() {
  clearInterval(videoTimer);
  clearInterval(pingTimer);
  clearTimeout(reconnectTimer);
  if (ctx) silenceAll();
  if (captureNode) { captureNode.port.onmessage = null; captureNode.disconnect(); captureNode = null; }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close();
  const w = ws;
  stream = ctx = ws = null;
  $("video").srcObject = null;
  $("video").onloadeddata = null;
  if (w) { w.onclose = w.onmessage = null; if (w.readyState <= 1) w.close(); }
  $("conn").textContent = replaced ? "open in another tab" : "disconnected"; $("conn").className = "badge off";
  setRunning(false);
  setPill("idle");
}

$("startBtn").onclick = () => (stream ? stop() : start().catch((e) => {
  $("visionNotice").textContent = `Could not start: ${e.message}`;
  $("visionNotice").dataset.status = "error";
}));
$("visionMode").onchange = (e) => send({ type: "set", vision_mode: e.target.value });
$("fps").onchange = () => stream && startVideo();
$("resetBtn").onclick = () => {
  if (ctx) stopPlayback(play.turn);
  play.resumable = null;
  send({ type: "reset" }); $("log").innerHTML = ""; $("interim").textContent = "";
  $("seeBubble").hidden = true; agentEl = null;
};
$("detailsToggle").onclick = () => {
  $("sessionDetails").open = !$("sessionDetails").open;
  if ($("sessionDetails").open) $("sessionDetails").scrollIntoView({ block: "nearest", behavior: "auto" });
};
$("sessionDetails").ontoggle = () => $("detailsToggle").setAttribute("aria-expanded", $("sessionDetails").open);
window.addEventListener("pagehide", stop);

setPill("idle");
