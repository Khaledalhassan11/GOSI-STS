/**
 * Wittify's speech socket, held by this browser on the server's behalf.
 *
 * Wittify answers only inside Saudi Arabia, and the server may be elsewhere. So
 * the server still decides what is said and when it stops, and asks for it over
 * the call's own socket; the connection to Wittify is made from here.
 *
 *   in   wittify.open {id, url} · wittify.send {id, data} · wittify.close {id}
 *   out  wittify.message {id, data} · wittify.audio {id, audio} · wittify.closed {id, code}
 *
 * The url carries the account's key. Never log it, store it or show it.
 */

import { base64FromArrayBuffer } from "./codec.js";

const OUT_RATE = 16_000; // what the call plays; a third of what Wittify sends, for the way back
const PING_MS = 20_000; // Wittify drops a line that is quiet for long
const TAPS = 63;

export class WittifyRelay {
  /** @param {(event: Record<string, unknown>) => void} send to the server */
  constructor(send) {
    this._send = send;
    this._id = 0;
    /** @type {WebSocket | null} */
    this._socket = null;
    this._ping = 0;
  }

  /** @param {any} event @returns {boolean} whether it was for the relay */
  handle(event) {
    if (event.type === "wittify.open") this._open(event.id, event.url);
    else if (event.type === "wittify.close") event.id === this._id && this.close();
    else if (event.type === "wittify.send") {
      if (event.id === this._id && this._socket?.readyState === WebSocket.OPEN) this._socket.send(event.data);
    } else return false;
    return true;
  }

  close() {
    clearInterval(this._ping);
    const socket = this._socket;
    this._socket = null; // first, so that its last messages are ignored
    socket?.close();
  }

  _open(id, url) {
    this.close();
    this._id = id;
    const socket = new WebSocket(url);
    socket.binaryType = "arraybuffer";
    this._socket = socket;
    let rate = 0;
    /** @type {Downsampler | null} */
    let down = null;

    socket.addEventListener("message", ({ data }) => {
      if (this._socket !== socket) return;
      if (typeof data !== "string") {
        const pcm = down ? down.push(data) : data;
        if (pcm.byteLength) this._send({ type: "wittify.audio", id, audio: base64FromArrayBuffer(pcm) });
        return;
      }
      const event = JSON.parse(data);
      if (event.type === "pong") return;
      if (event.type === "ready" || event.type === "start") {
        rate = event.sample_rate || rate;
        if (rate > OUT_RATE && rate % OUT_RATE === 0) {
          down = new Downsampler(rate / OUT_RATE); // a line starts clean
          event.sample_rate = OUT_RATE;
        }
      }
      this._send({ type: "wittify.message", id, data: JSON.stringify(event) });
    });
    socket.addEventListener("close", ({ code }) => {
      if (this._socket !== socket) return;
      this.close();
      this._send({ type: "wittify.closed", id, code });
    });
    this._ping = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send('{"type":"ping"}');
    }, PING_MS);
  }
}

/** PCM16 to a whole fraction of its rate, continuous across frames, which may end mid-sample. */
class Downsampler {
  /** @param {number} ratio */
  constructor(ratio) {
    this._ratio = ratio;
    this._taps = lowpass(0.45 / ratio);
    this._tail = new Float32Array(TAPS - 1);
    this._skip = 0;
    this._odd = new Uint8Array(0);
  }

  /** @param {ArrayBuffer} buffer @returns {ArrayBuffer} */
  push(buffer) {
    const bytes = new Uint8Array(this._odd.length + buffer.byteLength);
    bytes.set(this._odd);
    bytes.set(new Uint8Array(buffer), this._odd.length);
    const count = bytes.length >> 1;
    this._odd = bytes.slice(count * 2);
    const line = new Float32Array(TAPS - 1 + count);
    line.set(this._tail);
    line.set(new Int16Array(bytes.buffer, 0, count), TAPS - 1);
    const out = [];
    let i = this._skip;
    for (; i < count; i += this._ratio) {
      let sum = 0;
      for (let k = 0; k < TAPS; k++) sum += this._taps[k] * line[TAPS - 1 + i - k];
      out.push(Math.max(-32768, Math.min(32767, Math.round(sum))));
    }
    this._skip = i - count;
    this._tail = line.slice(count);
    return Int16Array.from(out).buffer;
  }
}

/** A windowed-sinc filter. @param {number} cutoff as a fraction of the sample rate */
function lowpass(cutoff) {
  const middle = (TAPS - 1) / 2;
  const taps = Array.from({ length: TAPS }, (_, i) => {
    const x = i - middle;
    const sinc = x === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * x) / (Math.PI * x);
    return sinc * (0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (TAPS - 1)));
  });
  const sum = taps.reduce((a, b) => a + b, 0);
  return taps.map((t) => t / sum);
}
