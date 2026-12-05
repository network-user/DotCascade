// The talk panel. The mode chooses the call. Cascade runs Ded Moroz through recognition, a text model and a voice
// (ded-call.js). Haru is the dialogue model on /v1/dialogue: one weight listens and speaks, and this machine may not
// keep up with its frames.

import * as api from './api.js';
import { Recorder } from './audio.js';
import { AudioInput } from './audio-input.js';
import { DedCall } from './ded-call.js';
import { Dialogue } from './dialogue.js';
import { runHaruCall } from './haru-turn.js';
import { OptionForm, withServerDefaults } from './options.js';
import { TalkView } from './talk-view.js';

const $ = (id) => document.getElementById(id);

const MODE_KEY = 'dotcascade talk mode';
const CASCADE_HINT = 'Фраза уходит в распознавание, текстовая модель отвечает, голос её произносит. Haru не нужна.';
const HARU_HINT = 'Одна модель слушает и говорит сама. Фраза сначала заканчивается, потом Haru думает и отвечает целиком. На процессоре это может занять время. Нужны наушники.';

/** Карточка Haru, пока список пресетов не приехал. Основной пресет — Дед Мороз. */
const OPENING_CARD = {
  name: 'Дед Мороз',
  language: 'ru',
  speak_first: true,
  gender: 'male',
  relationship: 'Добрый волшебный друг ребёнка',
  situation: 'Тёплый новогодний звонок с ребёнком.',
  persona:
    'Ты Дед Мороз. Говоришь по-русски, тепло и коротко, как добрый дедушка по телефону. ' +
    'Иногда «Хо-хо-хо». Одно или два предложения и не больше одного вопроса. ' +
    'Не спрашиваешь адрес, не зовёшь в гости и не просишь открыть дверь.',
};

function storedMode() {
  try {
    return localStorage.getItem(MODE_KEY) === 'haru' ? 'haru' : 'cascade';
  } catch {
    return 'cascade';
  }
}

function storeMode(mode) {
  try {
    localStorage.setItem(MODE_KEY, mode);
  } catch {
    // The choice still stands for this visit when the browser keeps storage closed.
  }
}

/** A Haru failure in the words of this page. Cascade errors already arrive in Russian. */
function haruMessage(e) {
  if (e?.name === 'NotAllowedError') return 'Браузер не пустил к микрофону.';
  const message = e?.message || '';
  if (message.includes('refused the conversation')) return 'Haru не загружена или уже занята другим разговором.';
  if (message.includes('fallen') && message.includes('behind')) {
    return 'Haru не успевает за микрофоном на этой машине. Для звонка оставьте режим «Каскад».';
  }
  if (message.includes('closed the conversation')) return 'Сервер закрыл разговор Haru.';
  return message;
}

export class TalkPanel {
  #held = null;
  #options = null;
  #cardSet = false;
  #view = new TalkView($('talk-stage'));
  #voice = new AudioInput($('talk-voice-audio'));
  #ded;
  #busy;
  #haru = null;
  /** The Dialogue whose microphone is not open yet. */
  #starting = null;
  #recorder = null;
  #haruGen = 0;
  /** A Haru hang-up still waiting for the server, so a second click does not start another call. */
  #closing = false;
  #presets = [];
  #recognitionName = '';
  #fillingText = false;
  #textTokenSet = false;
  #savedBase = '';
  #localModelKeep = '';
  #apiModelKeep = '';

  /** `busy(running)` follows the start and the end of each conversation, which the panel's tab shows. */
  constructor(busy) {
    this.#busy = busy;
    this.#ded = new DedCall(
      this.#view,
      (text) => this.#status(text),
      (error) => this.#fail(error),
      (line) => this.#appendTalkLine(line),
    );
    $('talk-mode').value = storedMode();
    $('talk-mode').addEventListener('change', () => {
      storeMode(this.#mode());
      this.#ready();
    });
    $('talk-start').addEventListener('click', (event) => {
      // The second click of a double-click would hang up a call that just started, or start one that just ended.
      if (event.detail > 1) return;
      if (this.#inCall()) this.#hangUp();
      else this.#start();
    });
    $('talk-form').addEventListener('submit', (event) => event.preventDefault());
    $('talk-voice-form').addEventListener('submit', (event) => {
      event.preventDefault();
      this.#addVoice();
    });
    $('ded-voice').addEventListener('change', () => this.#showVoiceHint());
    $('ded-asr').addEventListener('change', () => this.#showAsrHint());
    $('ded-asr-add').addEventListener('click', () => void this.#addAsr());
    $('ded-asr-remove').addEventListener('click', () => void this.#removeAsr());
    for (const id of ['ded-name', 'ded-facts', 'ded-gift']) {
      $(id).addEventListener('input', () => this.#clearField(id));
    }
    $('ded-preset').addEventListener('change', () => this.#applyPreset());
    $('ded-text-source').addEventListener('change', () => void this.#chooseTextSource());
    $('ded-text-model').addEventListener('change', () => void this.#chooseTextModel());
    $('ded-text-api').addEventListener('change', () => void this.#chooseApiModel());
    $('ded-text-save').addEventListener('click', () => void this.#saveTextAgent());
    $('ded-text-clear').addEventListener('click', () => void this.#clearTextToken());
    $('talk-log-copy').addEventListener('click', () => void this.#copyTranscript());
    $('talk-log-download').addEventListener('click', () => this.#downloadTranscript());
    $('talk-log-close').addEventListener('click', () => $('talk-log').close());
    $('talk-log-dismiss').addEventListener('click', () => $('talk-log').close());
    void this.#loadCallSetup();
    this.#ready();
  }

  /** Whether a call is up or its microphone is still opening. */
  #inCall() {
    return this.#ded.running || this.#haru !== null || this.#starting !== null || this.#closing;
  }

  /** The mode chosen before the call. A call keeps the mode it started with, because the setup is hidden. */
  #mode() {
    return $('talk-mode').value === 'haru' ? 'haru' : 'cascade';
  }

  /** Shows the fields of the chosen mode. Haru's voice maker stays hidden until that model can take a recording. */
  #applyMode() {
    const haru = this.#mode() === 'haru';
    $('talk-cascade').hidden = haru;
    $('talk-haru').hidden = !haru;
    $('talk-mode-hint').textContent = haru ? HARU_HINT : CASCADE_HINT;
    $('talk-voice-maker').hidden = !haru || !this.#held?.model.voice_recordings;
  }

  /** Shows the dialogue model held, `held` of GET /speech/models, or that there is none; a call going on ends. */
  show(held) {
    // A refresh of the model list must not hang up a call that is already going.
    if (this.#inCall()) return;
    this.#end();
    this.#held = held;
    $('talk-form').hidden = false;
    if (held) {
      const kept = this.#options?.values() ?? {};
      this.#options = new OptionForm(withServerDefaults(held), $('talk-options'), $('talk-more'));
      if (!this.#cardSet) this.#options.restore(this.#card());
      this.#options.restore(kept);
      this.#cardSet = true;
    } else {
      this.#options = null;
      $('talk-options').replaceChildren();
      $('talk-more').replaceChildren();
      $('talk-more').closest('details').hidden = true;
    }
    this.#ready();
  }

  #ready() {
    const talking = this.#inCall();
    const haru = this.#mode() === 'haru';
    const button = $('talk-start');
    button.textContent = talking ? 'Положить трубку' : 'Начать разговор';
    button.classList.toggle('primary', !talking);
    button.classList.toggle('stop', talking);
    button.disabled = !talking && haru && !this.#held;
    button.title = button.disabled ? 'Сначала загрузите Haru' : '';
    $('talk-setup').hidden = talking;
    $('talk-dot').hidden = !talking;
    if (!talking) this.#applyMode();
  }

  #status(text) {
    $('talk-status').textContent = text;
  }

  #clearField(id) {
    $(id).removeAttribute('aria-invalid');
    const error = $(`${id}-error`);
    if (error) error.hidden = true;
  }

  /** Shows a failure next to its cause: an option's field, or below the conversation. */
  #fail(e) {
    if (!this.#inCall()) $('talk-setup').hidden = false;
    const message = this.#mode() === 'haru'
      ? haruMessage(e)
      : (e.name === 'NotAllowedError' ? 'Браузер не пустил к микрофону.' : e.message);
    const field = e.param?.split('.').pop();
    if (!(field && this.#options?.showError(field, e.message))) {
      $('talk-error').textContent = message;
      $('talk-error').hidden = false;
    }
  }

  async #loadCallSetup() {
    await this.#loadVoices();
    await this.#loadAsrModels();
    await this.#loadPresets();
    await this.#loadTextAgent();
    this.#applyPreset();
  }

  async #loadPresets() {
    try {
      const res = await fetch('/api/presets');
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#presets = data.presets || [];
      const select = $('ded-preset');
      if (!this.#presets.length) return;
      select.replaceChildren();
      for (const preset of this.#presets) {
        const option = document.createElement('option');
        option.value = preset.id;
        option.textContent = preset.title || preset.id;
        select.append(option);
      }
      if ([...select.options].some((option) => option.value === data.default)) select.value = data.default;
    } catch (e) {
      $('ded-preset-hint').textContent = e.message || 'Не удалось загрузить пресеты';
    }
  }

  #selectedPreset() {
    const id = $('ded-preset').value;
    return this.#presets.find((preset) => preset.id === id) || null;
  }

  /** Подставляет голос и карточку Haru. Правила каскада остаются на сервере, по id пресета. */
  #applyPreset() {
    const preset = this.#selectedPreset();
    if (!preset) return;
    $('ded-preset-hint').textContent = preset.hint || '';
    const voice = $('ded-voice');
    if ([...voice.options].some((option) => option.value === preset.voice)) {
      voice.value = preset.voice;
      this.#showVoiceHint();
    }
    this.#options?.restore(this.#card());
  }

  #card() {
    const preset = this.#selectedPreset();
    if (!preset) return OPENING_CARD;
    return {
      name: preset.speaker,
      language: 'ru',
      speak_first: true,
      gender: 'male',
      relationship: 'Добрый волшебный друг ребёнка',
      situation: 'Тёплый новогодний звонок с ребёнком.',
      persona: preset.persona,
    };
  }

  /** The form's options, with the preset card filling anything the form left empty. Gender stays male. */
  #haruOptions() {
    const options = { ...(this.#options?.values() ?? {}) };
    for (const [key, value] of Object.entries(this.#card())) {
      if (options[key] == null || options[key] === '') options[key] = value;
    }
    options.gender = 'male';
    if (!options.language || options.language === 'auto') options.language = 'ru';
    return options;
  }

  async #loadVoices() {
    const select = $('ded-voice');
    try {
      const res = await fetch('/api/voices');
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#fillGrouped(select, data.voices || [], data.default);
      if (!select.options.length) this.#emptySelect(select, 'Голосов нет');
      select.disabled = !select.options.length || select.options[0].value === '';
      this.#showVoiceHint();
    } catch (e) {
      this.#emptySelect(select, 'Список не загрузился');
      $('ded-voice-hint').textContent = e.message || 'Не удалось загрузить голоса';
    }
  }

  /** Puts `rows` into `select`, one optgroup per `group`, keeping the catalog's order. */
  #fillGrouped(select, rows, preferred) {
    const keep = preferred || select.value;
    select.replaceChildren();
    let group = null;
    let parent = select;
    for (const row of rows) {
      const name = row.group || '';
      if (name !== group) {
        group = name;
        parent = name ? Object.assign(document.createElement('optgroup'), { label: name }) : select;
        if (parent !== select) select.append(parent);
      }
      const option = new Option(row.label || row.id, row.id);
      option.dataset.hint = row.hint || '';
      if (row.removable) option.dataset.removable = row.removable;
      parent.append(option);
    }
    if ([...select.options].some((option) => option.value === keep)) select.value = keep;
  }

  #emptySelect(select, label) {
    select.replaceChildren(new Option(label, ''));
    select.disabled = true;
  }

  #showVoiceHint() {
    const option = $('ded-voice').selectedOptions[0];
    $('ded-voice-hint').textContent = option?.dataset.hint
      || 'Ответы в звонке говорит Silero v5 на процессоре. Qwen ниже: те же голоса, что во вкладке «Сказать», на видеокарте.';
  }

  /**
   * The recognition model held on the Разобрать tab. The call's Qwen3-ASR option uses that model,
   * so the option names it.
   */
  showRecognition(held) {
    this.#recognitionName = held?.name || '';
    this.#annotateSpeechAsr();
  }

  #annotateSpeechAsr() {
    const option = document.querySelector('#ded-asr option[value="speech:qwen3-asr"]');
    if (!option) return;
    const name = this.#recognitionName;
    option.textContent = name ? `Qwen3-ASR, сейчас ${name}` : 'Qwen3-ASR, модель не загружена';
    option.dataset.hint = name
      ? `Берёт модель вкладки «Разобрать»: ${name}. На тишине может дописывать слова.`
      : 'Сначала на вкладке «Разобрать» выберите модель распознавания.';
    if ($('ded-asr').value === 'speech:qwen3-asr') this.#showAsrHint();
  }

  async #loadAsrModels(prefer) {
    const select = $('ded-asr');
    const keep = prefer || (select.value && select.value !== '' ? select.value : '');
    try {
      const res = await fetch('/api/asr-models');
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const chosen = (data.models || []).some((model) => model.id === keep) ? keep : data.default;
      this.#fillGrouped(select, data.models || [], chosen);
      if (!select.options.length) this.#emptySelect(select, 'Моделей нет');
      else select.disabled = false;
      this.#annotateSpeechAsr();
      this.#showAsrHint();
    } catch (e) {
      this.#emptySelect(select, 'Список не загрузился');
      $('ded-asr-hint').textContent = e.message || 'Не удалось загрузить распознавание';
    }
  }

  #showAsrHint() {
    const option = $('ded-asr')?.selectedOptions[0];
    $('ded-asr-hint').textContent = option?.dataset.hint || '';
    const remove = $('ded-asr-remove');
    if (remove) remove.hidden = option?.dataset.removable !== 'true';
  }

  async #addAsr() {
    const error = $('ded-asr-error');
    error.hidden = true;
    try {
      const res = await fetch('/api/asr-models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          label: $('ded-asr-label').value,
          model: $('ded-asr-model').value,
          language: $('ded-asr-language').value,
          head: $('ded-asr-head').value,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      $('ded-asr-label').value = '';
      $('ded-asr-model').value = '';
      await this.#loadAsrModels(data.model?.id);
    } catch (e) {
      error.textContent = e.message || 'Не удалось добавить модель';
      error.hidden = false;
    }
  }

  async #removeAsr() {
    const id = $('ded-asr')?.value;
    const error = $('ded-asr-error');
    error.hidden = true;
    if (!id) return;
    try {
      const res = await fetch('/api/asr-models/remove', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      await this.#loadAsrModels(data.default);
    } catch (e) {
      error.textContent = e.message || 'Не удалось убрать модель';
      error.hidden = false;
    }
  }

  async #start() {
    if (this.#mode() === 'haru') {
      await this.#startHaru();
      return;
    }
    const missing = [
      ['ded-name', 'Нужно имя ребёнка.'],
      ['ded-facts', 'Нужно, что ребёнок любит и умеет.'],
      ['ded-gift', 'Нужен подарок, который можно обещать.'],
    ].filter(([id]) => !$(id).value.trim());
    for (const id of ['ded-name', 'ded-facts', 'ded-gift']) this.#clearField(id);
    if (missing.length) {
      const [id, message] = missing[0];
      $(id).setAttribute('aria-invalid', 'true');
      $(`${id}-error`).textContent = message;
      $(`${id}-error`).hidden = false;
      $(id).focus();
      return;
    }
    const textChoice = this.#textChoice();
    if (!textChoice) return;
    $('talk-error').hidden = true;
    const name = $('ded-name').value.trim();
    const facts = $('ded-facts').value.trim();
    const gift = $('ded-gift').value.trim();
    const preset = this.#selectedPreset();
    const speaker = preset?.speaker || 'Дед Мороз';
    $('talk-stage').hidden = false;
    this.#clearTalkLog();
    this.#view.start(speaker);
    this.#busy(true);
    const pending = this.#ded.start({
      name,
      facts,
      gift,
      voice: $('ded-voice').value,
      preset: preset?.id || 'ded-moroz',
      speaker,
      asr: $('ded-asr')?.value || '',
      textModel: textChoice.id,
      textModelLabel: textChoice.label,
    });
    this.#ready();
    try {
      await pending;
    } catch {
      // DedCall already reported this through onFail. A greeting already spoken still has a transcript.
      this.#showTranscript(this.#ded.transcript());
    }
    if (!this.#ded.running) {
      this.#view.stop();
      this.#status('');
      this.#busy(false);
    }
    this.#ready();
  }

  /** Opens /v1/dialogue and feeds it the microphone at the rate the model reports. */
  async #startHaru() {
    if (this.#inCall() || !this.#held) return;
    const gen = ++this.#haruGen;
    $('talk-error').hidden = true;
    this.#options?.clearErrors();
    const dialogue = new Dialogue(
      (samples, rate, time, text) => this.#view.said(samples, rate, time, text),
      (e) => {
        if (this.#haru !== dialogue && this.#starting !== dialogue) return;
        void this.#stopHaru(false);
        this.#fail(e);
      },
      true,
    );
    this.#starting = dialogue;
    $('talk-stage').hidden = false;
    const speaker = this.#selectedPreset()?.speaker || 'Дед Мороз';
    this.#view.start(speaker);
    this.#busy(true);
    this.#status('Соединяюсь с Haru');
    this.#ready();
    let recorder = null;
    try {
      const options = this.#haruOptions();
      const rate = await dialogue.open(options);
      if (this.#haruGen !== gen) {
        dialogue.abort();
        return;
      }
      recorder = new Recorder(rate);
      await recorder.start();
      if (this.#haruGen !== gen) {
        dialogue.abort();
        await recorder.stop();
        return;
      }
      this.#starting = null;
      this.#haru = dialogue;
      this.#recorder = recorder;
      this.#ready();
      await runHaruCall({
        dialogue,
        recorder,
        view: this.#view,
        speaker,
        speakFirst: options.speak_first !== false,
        alive: () => this.#haru === dialogue && this.#haruGen === gen,
        status: (text) => this.#status(text),
      });
      if (this.#haru === dialogue && this.#haruGen === gen) await this.#stopHaru(true);
    } catch (e) {
      if (this.#haruGen !== gen) return;
      await this.#stopHaru(false);
      if (e?.name !== 'AbortError') this.#fail(e);
    }
  }

  /**
   * Drops the Haru call. `graceful` asks the server to answer what was already sent. The generation moves first, so an
   * open() still settling does not attach its microphone afterwards.
   */
  async #stopHaru(graceful) {
    if (this.#closing) return;
    this.#closing = true;
    this.#haruGen += 1;
    const dialogue = this.#haru || this.#starting;
    const recorder = this.#recorder;
    this.#haru = null;
    this.#starting = null;
    this.#recorder = null;
    try {
      if (recorder) await recorder.stop();
      if (!dialogue) return;
      // The phrase already went to Haru, or the caller hung up. The tail of the microphone is not a new turn.
      if (graceful) await dialogue.hangUp();
      else dialogue.abort();
    } catch {
      dialogue?.abort();
    } finally {
      this.#closing = false;
      this.#view.stop();
      this.#status('');
      this.#busy(false);
      this.#ready();
    }
  }

  /** Ends the call and leaves the stage as it was. */
  async #hangUp() {
    if (this.#haru || this.#starting || this.#closing) {
      await this.#stopHaru(true);
      $('talk-error').hidden = true;
      return;
    }
    await this.#ded.stop();
    const call = this.#ded.transcript();
    this.#view.stop();
    this.#status('');
    this.#busy(false);
    $('talk-error').hidden = true;
    this.#ready();
    this.#showTranscript(call);
  }

  /** Ends a call that is starting or going on, without waiting for the server. */
  #end() {
    this.#haruGen += 1;
    const dialogue = this.#haru || this.#starting;
    const recorder = this.#recorder;
    this.#haru = null;
    this.#starting = null;
    this.#recorder = null;
    dialogue?.abort();
    if (recorder) void recorder.stop();
    void this.#ded.stop();
    this.#view.stop();
    this.#status('');
    this.#busy(false);
  }

  async #addVoice() {
    const name = $('talk-voice-name');
    const error = $('talk-voice-error');
    error.hidden = true;
    name.removeAttribute('aria-invalid');
    const fail = (message) => {
      error.textContent = message;
      error.hidden = false;
    };
    if (!this.#voice.given) return fail('Drop, choose or record a recording of the voice first.');
    if (!name.value.trim()) {
      name.setAttribute('aria-invalid', 'true');
      name.focus();
      return fail('Name the voice, so that you can choose it.');
    }
    $('talk-voice-add').disabled = true;
    $('talk-voice-status').textContent = 'Собираю голос';
    try {
      const recording = await this.#voice.wav(this.#held.model.sample_rate);
      this.show(await api.addVoice(name.value.trim(), recording, 'dialogue'));
      this.#options.select('voice', name.value.trim());
      $('talk-voice-status').textContent = `Добавлен ${name.value.trim()}, он уже выбран выше.`;
      name.value = '';
    } catch (e) {
      $('talk-voice-status').textContent = '';
      if (e.param === 'file') this.#voice.fail(e.message);
      else fail(e.message);
    } finally {
      $('talk-voice-add').disabled = false;
    }
  }

  async #loadTextAgent() {
    try {
      const res = await fetch('/api/text-agent');
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#fillTextAgent(data);
    } catch (e) {
      this.#textError(e.message || 'Не удалось загрузить текстовую модель');
    }
  }

  #textSource() {
    return $('ded-text-source').value === 'api' ? 'api' : 'local';
  }

  /** Shows the list that matches the source. The other list stays filled, but it is not the call. */
  #applyTextSource(source) {
    const api = source === 'api';
    $('ded-text-local-field').hidden = api;
    $('ded-text-api-field').hidden = !api;
  }

  /**
   * Model id and the name written into the transcript. API without a saved address, a token or a
   * model stops here, so the call cannot keep the computer model that used to stay selected.
   * A typed address counts only after «Сохранить».
   */
  #textChoice() {
    if (this.#textSource() === 'api') {
      const option = $('ded-text-api').selectedOptions[0];
      const model = option?.value || '';
      const typed = $('ded-text-base').value.trim();
      if (!model || !this.#textTokenSet || !this.#savedBase || typed !== this.#savedBase) {
        this.#apiNeeded();
        return null;
      }
      return { id: model, label: option.dataset.label || model };
    }
    const option = $('ded-text-model').selectedOptions[0];
    if (!option?.value || option.dataset.ready !== 'true') {
      const message = option?.dataset.detail || 'Эта модель сейчас не отвечает на компьютере.';
      this.#textError(message);
      $('talk-error').textContent = message;
      $('talk-error').hidden = false;
      return null;
    }
    return { id: option.value, label: option.dataset.label || option.value };
  }

  #apiNeeded() {
    const typed = $('ded-text-base').value.trim();
    let message = 'Для текста по API нужны адрес и токен.';
    if (!this.#textTokenSet && !$('ded-text-token').value.trim()) {
      message = 'Впишите токен и нажмите «Сохранить».';
    } else if (!$('ded-text-api').value) {
      message = 'Список моделей пуст. Впишите адрес и токен, затем «Сохранить».';
    } else if (!typed) {
      message = 'Впишите адрес и нажмите «Сохранить».';
    } else if (!this.#savedBase || typed !== this.#savedBase) {
      message = 'Адрес ещё не сохранён. Нажмите «Сохранить».';
    }
    this.#textError(message);
    $('talk-error').textContent = message;
    $('talk-error').hidden = false;
    $('ded-text-source').value = 'api';
    this.#applyTextSource('api');
    if (!typed) $('ded-text-base').focus();
    else if (!this.#textTokenSet && !$('ded-text-token').value.trim()) $('ded-text-token').focus();
  }

  #fillTextAgent(data, clearToken) {
    this.#fillingText = true;
    const nextBase = typeof data.base_url === 'string' ? data.base_url : '';
    const typedBase = $('ded-text-base').value.trim();
    if (!typedBase || typedBase === this.#savedBase || typedBase === nextBase.trim()) {
      $('ded-text-base').value = nextBase;
    }
    $('ded-text-extra').value = data.extra || '';
    this.#textTokenSet = Boolean(data.token_set);
    this.#savedBase = nextBase.trim();
    const models = data.models || [];
    const source = data.provider === 'api' ? 'api' : 'local';
    $('ded-text-source').value = source;
    this.#fillLocalModels(models, source === 'local' ? data.model : this.#localModelKeep);
    this.#fillApiModels(models, source === 'api' ? data.model : this.#apiModelKeep);
    this.#localModelKeep = $('ded-text-model').value;
    this.#apiModelKeep = $('ded-text-api').value;
    this.#applyTextSource(source);
    if (clearToken || !data.token_set || !$('ded-text-token').value) $('ded-text-token').value = '';
    $('ded-text-token').placeholder = data.token_set ? 'Токен сохранён. Пустое поле его не стирает.' : '';
    $('ded-text-clear').hidden = !data.token_set;
    this.#fillingText = false;
    this.#showTextHint();
  }

  #fillLocalModels(models, selected) {
    const select = $('ded-text-model');
    const preferred = selected || this.#localModelKeep || select.value;
    select.replaceChildren();
    let readyId = '';
    for (const model of models) {
      if ((model.provider || 'local') !== 'local') continue;
      const option = document.createElement('option');
      const label = model.label || model.id;
      let text = label;
      if (model.ready !== 'true') {
        text += model.present === 'true' ? ' - не загружена' : ' - нет файла';
      } else if (!readyId) {
        readyId = model.id;
      }
      option.value = model.id;
      option.textContent = text;
      option.dataset.label = label;
      option.dataset.detail = model.detail || '';
      option.dataset.ready = model.ready || '';
      select.append(option);
    }
    const ids = [...select.options].map((option) => option.value);
    if (ids.includes(preferred)) select.value = preferred;
    else if (readyId) select.value = readyId;
  }

  #fillApiModels(models, selected) {
    const select = $('ded-text-api');
    const items = models.filter((model) => model.provider && model.provider !== 'local');
    select.replaceChildren();
    if (!items.length) {
      const option = document.createElement('option');
      option.value = '';
      option.textContent = 'Нет моделей';
      select.append(option);
      return;
    }
    for (const model of items) {
      const option = document.createElement('option');
      option.value = model.id;
      option.textContent = model.id;
      option.dataset.label = model.id;
      option.dataset.detail = model.detail || '';
      select.append(option);
    }
    const ids = items.map((model) => model.id);
    const preferred = selected || this.#apiModelKeep;
    const fallback = ids.find((id) => id.toLowerCase() === 'deepseek-v4-flash')
      || ids.find((id) => id.toLowerCase().includes('deepseek'))
      || ids[0];
    select.value = ids.includes(preferred) ? preferred : fallback;
  }

  #showTextHint() {
    if (this.#textSource() === 'api') {
      const option = $('ded-text-api').selectedOptions[0];
      if (!option?.value) {
        $('ded-text-api-hint').textContent = 'Список пуст. Впишите адрес и токен, затем «Сохранить».';
        return;
      }
      if (!this.#savedBase || !this.#textTokenSet) {
        $('ded-text-api-hint').textContent = 'Адрес и токен записываются кнопкой «Сохранить» и остаются на следующие звонки.';
        return;
      }
      $('ded-text-api-hint').textContent = 'Адрес и токен сохранены. Звонок идёт на выбранную модель.';
      return;
    }
    const option = $('ded-text-model').selectedOptions[0];
    $('ded-text-model-hint').textContent = option?.dataset.detail
      || 'Она читает фразу и историю разговора, затем отдаёт текст голосу.';
  }

  async #chooseTextSource() {
    if (this.#fillingText) return;
    const source = this.#textSource();
    this.#applyTextSource(source);
    this.#showTextHint();
    this.#textError('');
    $('talk-error').hidden = true;
    if (source === 'api') {
      const model = $('ded-text-api').value;
      const typed = $('ded-text-base').value.trim();
      if (model && this.#textTokenSet && this.#savedBase && typed === this.#savedBase) {
        await this.#postText({ provider: 'api', model });
        return;
      }
      if (!typed) $('ded-text-base').focus();
      return;
    }
    const option = $('ded-text-model').selectedOptions[0];
    if (!option?.value || option.dataset.ready !== 'true') {
      this.#textError(option?.dataset.detail || 'Эта модель сейчас не отвечает на компьютере.');
      return;
    }
    await this.#postText({ provider: 'local', model: option.value });
  }

  async #chooseTextModel() {
    if (this.#fillingText) return;
    this.#showTextHint();
    this.#textError('');
    const option = $('ded-text-model').selectedOptions[0];
    if (!option?.value || option.dataset.ready !== 'true') {
      this.#textError(option?.dataset.detail || 'Эта модель сейчас не отвечает.');
      if (this.#localModelKeep) $('ded-text-model').value = this.#localModelKeep;
      this.#showTextHint();
      return;
    }
    await this.#postText({ provider: 'local', model: option.value });
  }

  async #chooseApiModel() {
    if (this.#fillingText) return;
    this.#showTextHint();
    this.#textError('');
    const model = $('ded-text-api').value;
    if (!model) {
      this.#apiNeeded();
      return;
    }
    await this.#postText({ provider: 'api', model });
  }

  async #postText(body) {
    try {
      const res = await fetch('/api/text-agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#fillTextAgent(data);
    } catch (e) {
      if (body.provider === 'local' && this.#localModelKeep) $('ded-text-model').value = this.#localModelKeep;
      if (body.provider === 'api' && this.#apiModelKeep) $('ded-text-api').value = this.#apiModelKeep;
      this.#showTextHint();
      this.#textError(e.message || 'Не удалось выбрать модель');
    }
  }

  async #saveTextAgent() {
    this.#textError('');
    const base = $('ded-text-base').value.trim();
    const token = $('ded-text-token').value.trim();
    if (!base || (!token && !this.#textTokenSet)) {
      this.#apiNeeded();
      return;
    }
    const body = {
      provider: 'api',
      base_url: base,
      extra: $('ded-text-extra').value,
      refresh: true,
    };
    if ($('ded-text-api').value) body.model = $('ded-text-api').value;
    if (token) body.token = token;
    $('ded-text-save').disabled = true;
    try {
      const res = await fetch('/api/text-agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#fillTextAgent(data, true);
      $('talk-error').hidden = true;
    } catch (e) {
      this.#textError(e.message || 'Не удалось сохранить подключение');
    } finally {
      $('ded-text-save').disabled = false;
    }
  }

  async #clearTextToken() {
    this.#textError('');
    try {
      const res = await fetch('/api/text-agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: '', refresh: false }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      this.#fillTextAgent(data);
    } catch (e) {
      this.#textError(e.message || 'Не удалось забыть токен');
    }
  }

  #textError(message) {
    const error = $('ded-text-error');
    error.textContent = message || '';
    error.hidden = !message;
  }

  #clearTalkLog() {
    const list = $('talk-log-live');
    list.replaceChildren();
    list.hidden = true;
  }

  #appendTalkLine(line) {
    const item = document.createElement('li');
    item.textContent = `[${line.t}] ${line.role}: ${line.text}`;
    const list = $('talk-log-live');
    list.hidden = false;
    list.append(item);
    list.scrollTop = list.scrollHeight;
  }

  #transcriptText(call) {
    const lines = (call?.lines || []).map((line) => `[${line.t}] ${line.role}: ${line.text}`);
    return [
      `Разговор: ${call?.speaker || 'Дед Мороз'}`,
      `Ребёнок: ${call?.child || ''}`,
      `Текстовая модель: ${call?.model || ''}`,
      '',
      ...lines,
    ].join('\n');
  }

  #showTranscript(call) {
    if (!call?.lines?.length) return;
    $('talk-log-text').textContent = this.#transcriptText(call);
    const dialog = $('talk-log');
    if (!dialog.open) dialog.showModal();
  }

  async #copyTranscript() {
    const text = $('talk-log-text').textContent || '';
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement('textarea');
      area.value = text;
      $('talk-log').append(area);
      area.select();
      document.execCommand('copy');
      area.remove();
    }
  }

  #downloadTranscript() {
    const text = $('talk-log-text').textContent || '';
    const now = new Date();
    const pad = (value) => String(value).padStart(2, '0');
    const name = `razgovor-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}.txt`;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
    link.download = name;
    link.click();
    URL.revokeObjectURL(link.href);
  }
}
