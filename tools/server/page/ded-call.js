// A call with Ded Moroz over /api/session and /api/turn/stream. The microphone stays open: a pause ends a phrase,
// and speech during playback interrupts it. The talk stage hears the child on the upper lane and Ded on the lower one.

import { wavFile } from './wav.js';
import { TalkView } from './talk-view.js';

const BARGE_RMS = 0.04;
const BARGE_HOLD_MS = 300;
const ONSET_HOLD_MS = 180;
const SILENCE_END_MS = 800;
const MIN_UTTER_MS = 350;
const MAX_UTTER_MS = 20000;
const PREROLL_MS = 300;
const ONSET_FLOOR = 0.018;

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function floatToPcm16(input) {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const sample = Math.max(-1, Math.min(1, input[i]));
    out[i] = sample < 0 ? sample * 32768 : sample * 32767;
  }
  return out;
}

function b64ToInt16(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
}

function wavBlob(chunks, rate) {
  let total = 0;
  for (const chunk of chunks) total += chunk.length;
  const samples = new Int16Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }
  return wavFile(samples, rate);
}

async function readError(response) {
  const data = await response.json().catch(() => ({}));
  const error = data?.error;
  return new Error(typeof error === 'string' && error ? error : `HTTP ${response.status}`);
}

export class DedCall {
  #view;
  #onStatus;
  #onFail;
  #running = false;
  #speaker = 'Дед Мороз';
  #callGen = 0;
  #sessionId = null;
  #mode = 'off';
  #turnGen = 0;
  #turnAbort = null;
  #life = null;
  #playCtx = null;
  #nextTime = 0;
  #sources = [];
  #streamDone = false;
  #preroll = [];
  #prerollSamples = 0;
  #recChunks = [];
  #recSamples = 0;
  #noise = 0.008;
  #threshold = 0.02;
  #onsetSince = 0;
  #silenceSince = 0;
  #loudSince = 0;
  #mic = { stream: null, ctx: null, source: null, processor: null, sink: null, sampleRate: 16000 };
  #t0 = 0;
  #lines = [];
  #childName = '';
  #textModelLabel = '';
  #childAt = 0;
  #onLine;

  /**
   * `view` is the talk stage: heard() is the child, said() is Ded. `onStatus(text)` follows the call.
   * `onFail(error)` is a microphone refusal or a failed turn, not an unrecognized phrase and not an abort.
   * `onLine(line)` receives each transcript line as it is spoken.
   */
  constructor(view, onStatus, onFail, onLine) {
    this.#view = view;
    this.#onStatus = onStatus;
    this.#onFail = onFail;
    this.#onLine = onLine;
  }

  /** Whether a call is up, from the moment start begins until stop. */
  get running() {
    return this.#running;
  }

  /** Lines of this call, in order, for the transcript shown when the call ends. */
  transcript() {
    return {
      speaker: this.#speaker,
      child: this.#childName,
      model: this.#textModelLabel,
      lines: this.#lines.map((line) => ({ t: line.t, role: line.role, text: line.text })),
    };
  }

  /** Opens a session, plays its greeting once, then listens. Phrases go to /api/turn/stream. */
  async start({ name, facts, gift, voice, preset, speaker, asr, textModel, textModelLabel }) {
    if (this.#running) return;
    this.#speaker = speaker || 'Дед Мороз';
    this.#childName = name || 'Ребёнок';
    this.#textModelLabel = textModelLabel || textModel || 'Текстовая модель';
    this.#t0 = performance.now();
    this.#lines = [];
    this.#childAt = 0;
    const gen = ++this.#callGen;
    this.#running = true;
    this.#life = new AbortController();
    this.#resetVad();
    try {
      this.#ensurePlay();
      const micPromise = this.#startMic(gen);
      const sessionPromise = this.#openSession(
        { name, facts, gift, voice, preset, asr, textModel },
        this.#life.signal,
      );
      const [micR, sessionR] = await Promise.allSettled([micPromise, sessionPromise]);
      if (!this.#owns(gen)) return;
      if (micR.status === 'rejected' || sessionR.status === 'rejected' || micR.value !== true) {
        const err = micR.status === 'rejected'
          ? micR.reason
          : sessionR.status === 'rejected'
            ? sessionR.reason
            : new Error('Микрофон не открылся.');
        throw err;
      }
      const data = sessionR.value;
      if (!data?.session_id || !data.greeting?.audio) throw new Error('Сервер не прислал приветствие.');
      this.#sessionId = data.session_id;
      await this.#playGreeting(data.greeting);
    } catch (err) {
      if (!this.#owns(gen)) return;
      const aborted = err?.name === 'AbortError';
      this.#shutdown();
      if (aborted) return;
      this.#onFail(err);
      throw err;
    }
  }

  /** Aborts the turn, stops the microphone and playback, and drops the session. */
  async stop() {
    this.#callGen += 1;
    this.#shutdown();
  }

  #owns(gen) {
    return gen === this.#callGen && this.#running;
  }

  /** One spoken line. `at` is performance.now() from the start of this call. */
  #note(role, text, at) {
    const clean = String(text || '').trim();
    if (!clean) return;
    const total = Math.max(0, Math.round((at - this.#t0) / 1000));
    const line = {
      t: `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`,
      role,
      text: clean,
    };
    this.#lines.push(line);
    this.#onLine?.(line);
  }

  async #openSession(fields, signal) {
    const res = await fetch('/api/session', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: fields.name,
        facts: fields.facts,
        gift: fields.gift,
        voice: fields.voice,
        preset: fields.preset || 'ded-moroz',
        asr: fields.asr || '',
        text_model: fields.textModel || '',
        prepare_greeting: true,
      }),
      signal,
    });
    if (!res.ok) throw await readError(res);
    return res.json();
  }

  async #startMic(gen) {
    if (!navigator.mediaDevices?.getUserMedia) {
      const error = new Error('Браузер не даёт доступ к микрофону.');
      error.name = 'NotAllowedError';
      throw error;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: false,
        channelCount: 1,
      },
    });
    if (gen !== this.#callGen) {
      stream.getTracks().forEach((track) => track.stop());
      return false;
    }
    let ctx;
    try {
      ctx = new AudioContext({ sampleRate: 16000 });
    } catch {
      ctx = new AudioContext();
    }
    if (gen !== this.#callGen) {
      stream.getTracks().forEach((track) => track.stop());
      void ctx.close();
      return false;
    }
    if (ctx.state === 'suspended') await ctx.resume();
    if (gen !== this.#callGen) {
      stream.getTracks().forEach((track) => track.stop());
      void ctx.close();
      return false;
    }
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(1024, 1, 1);
    const sink = ctx.createGain();
    sink.gain.value = 0;
    processor.addEventListener('audioprocess', (event) => {
      if (gen !== this.#callGen) return;
      this.#onAudioProcess(event);
    });
    source.connect(processor);
    processor.connect(sink);
    sink.connect(ctx.destination);
    this.#mic = { stream, ctx, source, processor, sink, sampleRate: ctx.sampleRate };
    return true;
  }

  #stopMic() {
    const mic = this.#mic;
    if (mic.processor) {
      try { mic.processor.disconnect(); } catch { /* already disconnected */ }
    }
    if (mic.sink) {
      try { mic.sink.disconnect(); } catch { /* already disconnected */ }
    }
    if (mic.source) {
      try { mic.source.disconnect(); } catch { /* already disconnected */ }
    }
    if (mic.stream) mic.stream.getTracks().forEach((track) => track.stop());
    if (mic.ctx) {
      try { void mic.ctx.close(); } catch { /* already closed */ }
    }
    this.#mic = { stream: null, ctx: null, source: null, processor: null, sink: null, sampleRate: 16000 };
    this.#mode = 'off';
    this.#resetVad();
  }

  #resetVad() {
    this.#preroll = [];
    this.#prerollSamples = 0;
    this.#recChunks = [];
    this.#recSamples = 0;
    this.#noise = 0.008;
    this.#threshold = 0.02;
    this.#onsetSince = 0;
    this.#silenceSince = 0;
    this.#loudSince = 0;
  }

  #shutdown() {
    this.#running = false;
    this.#turnGen += 1;
    this.#life?.abort();
    this.#life = null;
    const turn = this.#turnAbort;
    this.#turnAbort = null;
    turn?.abort();
    this.#closePlay();
    this.#stopMic();
    this.#sessionId = null;
    this.#streamDone = false;
  }

  #onAudioProcess(event) {
    if (!this.#running || !this.#sessionId || this.#mode === 'off') return;
    const input = event.inputBuffer.getChannelData(0);
    if (!input.length) return;
    const rate = this.#mic.sampleRate || 16000;
    this.#view.heard(input, rate, TalkView.now() - input.length / rate);
    let sum = 0;
    for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
    const rms = Math.sqrt(sum / input.length);
    const pcm = floatToPcm16(input);
    this.#pushPreroll(pcm);
    const now = performance.now();

    if (this.#mode === 'listen') {
      if (rms < this.#threshold) {
        this.#noise = this.#noise * 0.95 + rms * 0.05;
        this.#threshold = Math.max(ONSET_FLOOR, this.#noise * 3.5);
        this.#onsetSince = 0;
      } else if (!this.#onsetSince) {
        this.#onsetSince = now;
      } else if (now - this.#onsetSince >= ONSET_HOLD_MS) {
        this.#beginCapture();
      }
      return;
    }

    if (this.#mode === 'capture') {
      this.#recChunks.push(pcm);
      this.#recSamples += pcm.length;
      const utterMs = (this.#recSamples / rate) * 1000;
      if (utterMs >= MAX_UTTER_MS) {
        this.#finishCapture();
        return;
      }
      if (rms > this.#threshold) this.#silenceSince = 0;
      else if (!this.#silenceSince) this.#silenceSince = now;
      else if (now - this.#silenceSince >= SILENCE_END_MS) this.#finishCapture();
      return;
    }

    if (this.#mode === 'speak') {
      if (rms > BARGE_RMS) {
        if (!this.#loudSince) this.#loudSince = now;
        else if (now - this.#loudSince >= BARGE_HOLD_MS) this.#bargeIn();
      } else {
        this.#loudSince = 0;
      }
    }
  }

  #pushPreroll(pcm) {
    this.#preroll.push(pcm);
    this.#prerollSamples += pcm.length;
    const keep = Math.floor((this.#mic.sampleRate || 16000) * (PREROLL_MS / 1000));
    while (this.#preroll.length > 1 && this.#prerollSamples - this.#preroll[0].length >= keep) {
      this.#prerollSamples -= this.#preroll.shift().length;
    }
  }

  #beginCapture() {
    this.#mode = 'capture';
    this.#recChunks = this.#preroll.map((chunk) => chunk.slice());
    this.#recSamples = this.#recChunks.reduce((n, chunk) => n + chunk.length, 0);
    this.#silenceSince = 0;
    this.#onsetSince = 0;
    this.#loudSince = 0;
    this.#onStatus('Слышу тебя');
  }

  #finishCapture() {
    if (this.#mode !== 'capture') return;
    const rate = this.#mic.sampleRate || 16000;
    const utterMs = (this.#recSamples / rate) * 1000;
    const chunks = this.#recChunks;
    this.#recChunks = [];
    this.#recSamples = 0;
    this.#silenceSince = 0;
    if (utterMs < MIN_UTTER_MS) {
      this.#armListen();
      return;
    }
    this.#mode = 'think';
    this.#childAt = performance.now();
    void this.#sendTurn(wavBlob(chunks, rate));
  }

  #armListen() {
    if (!this.#running || !this.#sessionId) return;
    this.#mode = 'listen';
    this.#onsetSince = 0;
    this.#silenceSince = 0;
    this.#loudSince = 0;
    this.#onStatus('Слушаю тебя');
  }

  #ensurePlay() {
    if (!this.#playCtx || this.#playCtx.state === 'closed') {
      try {
        this.#playCtx = new AudioContext({ sampleRate: 24000 });
      } catch {
        this.#playCtx = new AudioContext();
      }
    }
    if (this.#playCtx.state === 'suspended') void this.#playCtx.resume();
  }

  /** Schedules one PCM chunk. Returns false when there is nothing to play, so the caller can keep the caption. */
  #enqueuePcm(b64, rate, text) {
    if (!this.#running || !b64) return false;
    this.#ensurePlay();
    const pcm = b64ToInt16(b64);
    if (!pcm.length || !this.#playCtx) return false;
    const playRate = rate || 24000;
    const samples = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
    const audioBuf = this.#playCtx.createBuffer(1, samples.length, playRate);
    audioBuf.copyToChannel(samples, 0);
    const src = this.#playCtx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this.#playCtx.destination);
    const now = this.#playCtx.currentTime;
    if (this.#nextTime < now + 0.03) this.#nextTime = now + 0.04;
    const at = this.#nextTime;
    src.start(at);
    this.#nextTime += audioBuf.duration;
    this.#sources.push(src);
    src.onended = () => {
      const index = this.#sources.indexOf(src);
      if (index >= 0) this.#sources.splice(index, 1);
    };
    // The view's clock is performance.now(); the context's time maps to it by their difference now.
    const time = TalkView.now() + (at - this.#playCtx.currentTime);
    this.#view.said(samples, playRate, time, text || '');
    return true;
  }

  #stopPlayback() {
    const sources = this.#sources;
    this.#sources = [];
    this.#nextTime = 0;
    for (const src of sources) {
      try { src.stop(); } catch { /* already stopped */ }
    }
  }

  #closePlay() {
    this.#stopPlayback();
    const ctx = this.#playCtx;
    this.#playCtx = null;
    if (ctx) {
      try { void ctx.close(); } catch { /* already closed */ }
    }
  }

  #playbackIdle() {
    if (!this.#playCtx) return true;
    return this.#sources.length === 0 && this.#playCtx.currentTime >= this.#nextTime - 0.03;
  }

  #bargeIn() {
    if (this.#mode !== 'speak' || !this.#sessionId || !this.#running) return;
    this.#turnGen += 1;
    const ctrl = this.#turnAbort;
    this.#turnAbort = null;
    this.#stopPlayback();
    this.#beginCapture();
    ctrl?.abort();
    const sessionId = this.#sessionId;
    void fetch('/api/interrupt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId }),
    }).catch(() => {});
  }

  async #playGreeting(greeting) {
    const gen = ++this.#turnGen;
    this.#mode = 'speak';
    this.#loudSince = 0;
    this.#streamDone = true;
    this.#onStatus(`${this.#speaker} говорит`);
    this.#note(this.#speaker, greeting.text || '', performance.now());
    this.#enqueuePcm(greeting.audio, greeting.rate, greeting.text || '');
    await this.#waitSpeak(gen);
  }

  async #waitSpeak(gen) {
    while (gen === this.#turnGen && this.#sessionId && this.#mode === 'speak') {
      if (this.#streamDone && this.#playbackIdle()) break;
      await delay(40);
    }
    if (gen !== this.#turnGen || !this.#sessionId || this.#mode !== 'speak') return;
    this.#armListen();
  }

  async #sendTurn(wav) {
    const gen = ++this.#turnGen;
    this.#mode = 'think';
    this.#streamDone = false;
    this.#onStatus(`${this.#speaker} думает…`);
    this.#stopPlayback();
    const form = new FormData();
    form.append('session_id', this.#sessionId);
    form.append('file', wav, 'turn.wav');
    const ctrl = new AbortController();
    this.#turnAbort = ctrl;
    let gotAudio = false;
    let caption = null;
    let loggedAnswer = false;
    try {
      const res = await fetch('/api/turn/stream', { method: 'POST', body: form, signal: ctrl.signal });
      if (gen !== this.#turnGen || !this.#sessionId) return;
      if (!res.ok) throw await readError(res);
      await this.#readNdjson(res, gen, (ev) => {
        if (gen !== this.#turnGen || !this.#sessionId) return;
        if (ev.type === 'user') this.#note(this.#childName, ev.text || '', this.#childAt || performance.now());
        if (ev.type === 'answer') caption = ev.text || '';
        if (ev.type === 'pcm') {
          if (!loggedAnswer && caption) {
            this.#note(this.#speaker, caption, performance.now());
            loggedAnswer = true;
          }
          const text = caption === null ? '' : caption;
          if (!this.#enqueuePcm(ev.audio, ev.rate, text)) return;
          if (caption !== null) caption = null;
          if (!gotAudio) {
            gotAudio = true;
            this.#mode = 'speak';
            this.#loudSince = 0;
            this.#onStatus(`${this.#speaker} говорит`);
          }
        }
        if (ev.type === 'error') throw new Error(ev.error || 'Сбой хода');
        if (ev.type === 'done') {
          if (!loggedAnswer && caption) this.#note(this.#speaker, caption, performance.now());
          this.#streamDone = true;
        }
      });
      this.#streamDone = true;
    } catch (err) {
      if (err?.name === 'AbortError' || gen !== this.#turnGen || !this.#running) return;
      if (String(err.message || '').includes('Ход прерван')) {
        if (this.#mode === 'think') this.#armListen();
        return;
      }
      const missed = String(err.message || '').includes('не распознана');
      if (!missed) this.#onFail(err);
      if (!this.#running || !this.#sessionId || this.#mode === 'capture') return;
      this.#stopPlayback();
      this.#armListen();
      return;
    }
    if (gen !== this.#turnGen || !this.#sessionId) return;
    if (!gotAudio) {
      this.#armListen();
      return;
    }
    await this.#waitSpeak(gen);
  }

  async #readNdjson(response, gen, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    const take = (line) => {
      const trimmed = line.trim();
      if (trimmed) onEvent(JSON.parse(trimmed));
    };
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (gen !== this.#turnGen || !this.#sessionId) {
          try { await reader.cancel(); } catch { /* already closed */ }
          return;
        }
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl = buf.indexOf('\n');
        while (nl >= 0) {
          take(buf.slice(0, nl));
          buf = buf.slice(nl + 1);
          nl = buf.indexOf('\n');
        }
      }
      buf += decoder.decode();
      if (gen === this.#turnGen && this.#sessionId && buf.trim()) take(buf);
    } catch (err) {
      try { await reader.cancel(); } catch { /* already closed */ }
      throw err;
    } finally {
      try { reader.releaseLock(); } catch { /* released */ }
    }
  }
}
