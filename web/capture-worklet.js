// AudioWorklet: microphone (device rate, e.g. 48 kHz) -> 16 kHz int16 frames of 512 samples (32 ms).
// Runs on the audio rendering thread, so capture never stalls on the UI thread.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;    // input samples per output sample
    this.pending = new Float32Array(0);
    this.pos = 0;                       // fractional read position in `pending`
    this.out = new Int16Array(512);
    this.n = 0;
  }

  process(inputs) {
    const x = inputs[0] && inputs[0][0];
    if (!x) return true;
    const buf = new Float32Array(this.pending.length + x.length);
    buf.set(this.pending);
    buf.set(x, this.pending.length);
    let pos = this.pos;
    while (pos + this.ratio <= buf.length) {
      // box-filter average over the input span = cheap anti-aliasing + decimation
      const a = Math.floor(pos), b = Math.max(a + 1, Math.floor(pos + this.ratio));
      let s = 0;
      for (let i = a; i < b; i++) s += buf[i];
      const v = Math.max(-1, Math.min(1, s / (b - a)));
      this.out[this.n++] = v < 0 ? v * 32768 : v * 32767;
      if (this.n === 512) {
        const frame = new Int16Array(this.out);
        this.port.postMessage(frame.buffer, [frame.buffer]);
        this.n = 0;
      }
      pos += this.ratio;
    }
    const keep = Math.floor(pos);
    this.pending = buf.slice(keep);
    this.pos = pos - keep;
    return true;
  }
}
registerProcessor("capture-processor", CaptureProcessor);
