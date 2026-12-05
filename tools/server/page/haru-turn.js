// One Haru turn on a CPU: the microphone keeps the phrase until it goes quiet, then the model hears that phrase
// and the silence after it, and only then the page plays the reply. A frame on this machine takes longer than the
// 133 ms it lasts, so the call does not try to stay in time with the microphone.

const SILENCE_END_MS = 800;
const MIN_UTTER_MS = 350;
const MAX_UTTER_MS = 20000;
const ONSET_HOLD_MS = 180;
const ONSET_FLOOR = 0.018;
const PREROLL_MS = 300;
const REPLY_S = 20;
const WAIT_S = 8;
const QUIET_S = 1.2;
const SPEECH_RMS = 500;

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function rmsOf(samples) {
  if (!samples.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / samples.length);
}

/** RMS on the same scale as 16-bit PCM. 500 is speech in the bench's Haru turn. */
function rmsInt16(samples) {
  return rmsOf(samples) * 32767;
}

function isWord(text) {
  return [...(text || '')].some((ch) => /[\p{L}\p{N}]/u.test(ch));
}

function isSpeech(frame) {
  return isWord(frame.text) || rmsInt16(frame.samples) >= SPEECH_RMS;
}

function concat(left, right) {
  if (!left.length) return right;
  const out = new Float32Array(left.length + right.length);
  out.set(left, 0);
  out.set(right, left.length);
  return out;
}

function resample(samples, fromRate, toRate) {
  if (!samples.length || fromRate === toRate) return samples;
  const steps = Math.max(1, Math.round(samples.length * toRate / fromRate));
  const out = new Float32Array(steps);
  const last = samples.length - 1;
  for (let i = 0; i < steps; i++) {
    const position = steps === 1 ? 0 : (i * last) / (steps - 1);
    const left = Math.floor(position);
    const frac = position - left;
    const right = Math.min(left + 1, last);
    out[i] = samples[left] * (1 - frac) + samples[right] * frac;
  }
  return out;
}

function framesOf(samples, frame) {
  const source = samples.length ? samples : new Float32Array(frame);
  const out = [];
  for (let start = 0; start < source.length; start += frame) {
    const piece = new Float32Array(frame);
    piece.set(source.subarray(start, Math.min(start + frame, source.length)));
    out.push(piece);
  }
  return out;
}

/**
 * Silence after the phrase, until Haru has spoken and then gone quiet.
 * A frame already waiting (the prompt) is the first one and is not answered by a new send.
 */
async function collectReply(dialogue, alive) {
  const frameS = dialogue.frame / dialogue.rate;
  const replyFrames = Math.ceil(REPLY_S / frameS);
  const waitFrames = Math.ceil(WAIT_S / frameS);
  const quietFrames = Math.ceil(QUIET_S / frameS);
  let spoken = false;
  let quiet = 0;
  let useReady = true;
  const play = [];
  for (let index = 0; index < replyFrames; index++) {
    if (!alive()) return [];
    let frame;
    if (useReady && dialogue.hasReady()) frame = dialogue.takeReady();
    else frame = await dialogue.exchange(new Float32Array(dialogue.frame));
    useReady = false;
    if (isSpeech(frame)) {
      spoken = true;
      quiet = 0;
      play.push(frame);
      continue;
    }
    if (spoken) {
      play.push(frame);
      quiet += 1;
      if (quiet >= quietFrames) break;
    } else if (index + 1 >= waitFrames) {
      break;
    }
  }
  return spoken ? play : [];
}

async function playReply(dialogue, frames, alive) {
  for (const frame of frames) {
    if (!alive()) return;
    dialogue.play(frame.samples, frame.text);
  }
  while (alive() && dialogue.playing()) await delay(40);
}

async function captureUtterance(recorder, view, alive) {
  await delay(300);
  if (!alive()) return null;
  recorder.take();
  const rate = recorder.rate;
  const prerollKeep = Math.floor(rate * (PREROLL_MS / 1000));
  let preroll = new Float32Array(0);
  let capture = null;
  let noise = 0.008;
  let threshold = 0.02;
  let onsetSince = 0;
  let silenceSince = 0;
  while (alive()) {
    await delay(100);
    if (!alive()) return null;
    const chunk = recorder.take();
    if (!chunk.length) continue;
    view.heard(chunk, rate, performance.now() / 1000 - chunk.length / rate);
    const level = rmsOf(chunk);
    const now = performance.now();
    if (!capture) {
      preroll = concat(preroll, chunk);
      if (preroll.length > prerollKeep) preroll = preroll.subarray(preroll.length - prerollKeep);
      if (level < threshold) {
        noise = noise * 0.95 + level * 0.05;
        threshold = Math.max(ONSET_FLOOR, noise * 3.5);
        onsetSince = 0;
      } else if (!onsetSince) {
        onsetSince = now;
      } else if (now - onsetSince >= ONSET_HOLD_MS) {
        capture = new Float32Array(preroll);
        silenceSince = 0;
      }
      continue;
    }
    capture = concat(capture, chunk);
    const utterMs = (capture.length / rate) * 1000;
    if (utterMs >= MAX_UTTER_MS) return capture;
    if (level > threshold) silenceSince = 0;
    else if (!silenceSince) silenceSince = now;
    else if (now - silenceSince >= SILENCE_END_MS) {
      if (utterMs < MIN_UTTER_MS) {
        capture = null;
        silenceSince = 0;
        continue;
      }
      return capture;
    }
  }
  return null;
}

async function feedUtterance(dialogue, samples, fromRate, alive) {
  const atRate = resample(samples, fromRate, dialogue.rate);
  for (const frame of framesOf(atRate, dialogue.frame)) {
    if (!alive()) return;
    await dialogue.exchange(frame);
  }
}

/**
 * Holds the call until `alive` is false. `speakFirst` waits out the greeting before the first listen.
 * `status` is a short line for the page. Throws when a frame never comes back.
 */
export async function runHaruCall({ dialogue, recorder, view, speaker, speakFirst, alive, status }) {
  await dialogue.waitForPrompt();
  if (!alive()) return;
  if (speakFirst) {
    status(`${speaker} думает`);
    const greeting = await collectReply(dialogue, alive);
    if (!alive()) return;
    if (greeting.length) {
      status(`${speaker} говорит`);
      await playReply(dialogue, greeting, alive);
    }
  } else if (dialogue.hasReady()) {
    dialogue.takeReady();
  }
  while (alive()) {
    status('Слушаю тебя');
    const uttered = await captureUtterance(recorder, view, alive);
    if (!alive() || !uttered) return;
    status(`${speaker} думает`);
    await feedUtterance(dialogue, uttered, recorder.rate, alive);
    if (!alive()) return;
    const reply = await collectReply(dialogue, alive);
    if (!alive()) return;
    if (!reply.length) {
      status(`${speaker} промолчал. Слушаю тебя`);
      continue;
    }
    status(`${speaker} говорит`);
    await playReply(dialogue, reply, alive);
  }
}
