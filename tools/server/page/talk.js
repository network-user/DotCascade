// The talk panel. The dialogue model's options stay on the form, and the call itself is Ded Moroz: name, facts, gift and
// voice start DedCall, which listens and speaks on the talk stage (talk-view.js, ded-call.js).

import * as api from './api.js';
import { AudioInput } from './audio-input.js';
import { DedCall } from './ded-call.js';
import { OptionForm, withServerDefaults } from './options.js';
import { TalkView } from './talk-view.js';

const $ = (id) => document.getElementById(id);

/** Карточка, с которой разговор открывается, пока взрослый не заполнил свои поля и не правил опции. */
const OPENING_CARD = {
  name: 'Дед Мороз',
  language: 'ru',
  speak_first: true,
  persona:
    'Ты Дед Мороз. Говоришь по-русски, тепло и коротко, как добрый дедушка по телефону. ' +
    'Рад услышать ребёнка. Отвечаешь одним или двумя предложениями и задаёшь не больше одного вопроса. ' +
    'Не спрашиваешь адрес, не зовёшь в гости и не просишь открыть дверь. ' +
    'Если ребёнок хочет закончить, тепло прощаешься.',
};

export class TalkPanel {
  #held = null;
  #options = null;
  #cardSet = false;
  #view = new TalkView($('talk-stage'));
  #voice = new AudioInput($('talk-voice-audio'));
  #ded;
  #busy;
  #preview = null;

  /** `busy(running)` follows the start and the end of each conversation, which the panel's tab shows. */
  constructor(busy) {
    this.#busy = busy;
    this.#ded = new DedCall(this.#view, (text) => this.#status(text), (error) => this.#fail(error));
    $('talk-start').addEventListener('click', (event) => {
      // The second click of a double-click would hang up a call that just started, or start one that just ended.
      if (event.detail > 1) return;
      if (this.#ded.running) this.#hangUp();
      else this.#start();
    });
    $('talk-voice-form').addEventListener('submit', (event) => {
      event.preventDefault();
      this.#addVoice();
    });
    $('ded-voice').addEventListener('change', () => {
      this.#stopPreview();
      this.#showVoiceHint();
    });
    $('ded-voice-play').addEventListener('click', () => void this.#previewVoice());
    void this.#loadVoices();
    this.#ready();
  }

  /** Shows the dialogue model held, `held` of GET /speech/models, or that there is none; a call going on ends. */
  show(held) {
    // A refresh of the model list must not hang up a call that is already going.
    if (this.#ded.running) return;
    this.#end();
    this.#held = held;
    $('talk-form').hidden = false;
    $('talk-voice-maker').hidden = !held?.model.voice_recordings;
    if (held) {
      const kept = this.#options?.values() ?? {};
      this.#options = new OptionForm(withServerDefaults(held), $('talk-options'), $('talk-more'));
      if (!this.#cardSet) this.#options.restore(OPENING_CARD);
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
    const talking = this.#ded.running;
    const button = $('talk-start');
    button.textContent = talking ? 'Положить трубку' : 'Начать разговор';
    button.classList.toggle('primary', !talking);
    button.classList.toggle('stop', talking);
    button.disabled = false;
    button.title = '';
    $('talk-setup').hidden = talking;
    $('talk-dot').hidden = !talking;
  }

  #status(text) {
    $('talk-status').textContent = text;
  }

  /** Shows a failure next to its cause: an option's field, or below the conversation. */
  #fail(e) {
    if (!this.#ded.running) $('talk-setup').hidden = false;
    const field = e.param?.split('.').pop();
    if (!(field && this.#options?.showError(field, e.message))) {
      $('talk-error').textContent = e.name === 'NotAllowedError' ? 'Браузер не пустил к микрофону.' : e.message;
      $('talk-error').hidden = false;
    }
  }

  async #loadVoices() {
    try {
      const res = await fetch('/api/voices');
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const select = $('ded-voice');
      select.replaceChildren();
      for (const voice of data.voices || []) {
        const option = document.createElement('option');
        option.value = voice.id;
        option.textContent = voice.label || voice.id;
        option.dataset.hint = voice.hint || '';
        select.append(option);
      }
      if ([...select.options].some((option) => option.value === data.default)) select.value = data.default;
      this.#showVoiceHint();
    } catch (e) {
      $('ded-voice-hint').textContent = e.message || 'Не удалось загрузить голоса';
    }
  }

  #showVoiceHint() {
    const option = $('ded-voice').selectedOptions[0];
    $('ded-voice-hint').textContent = option?.dataset.hint || '';
  }

  #stopPreview() {
    const audio = this.#preview;
    this.#preview = null;
    if (!audio) return;
    audio.pause();
    if (audio.src) URL.revokeObjectURL(audio.src);
  }

  /** Одна и та же фраза выбранным голосом, чтобы сравнить тембр до звонка. */
  async #previewVoice() {
    const button = $('ded-voice-play');
    const voice = $('ded-voice').value;
    if (!voice || button.disabled) return;
    this.#stopPreview();
    button.disabled = true;
    button.textContent = 'Готовлю…';
    try {
      const res = await fetch('/api/voice-preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ voice }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      const url = URL.createObjectURL(await res.blob());
      const audio = new Audio(url);
      this.#preview = audio;
      audio.addEventListener('ended', () => {
        if (this.#preview === audio) this.#preview = null;
        URL.revokeObjectURL(url);
      });
      await audio.play();
    } catch (e) {
      $('ded-voice-hint').textContent = e.message || 'Не удалось проиграть голос';
    } finally {
      button.disabled = false;
      button.textContent = 'Послушать';
    }
  }

  async #start() {
    const name = $('ded-name').value.trim();
    const facts = $('ded-facts').value.trim();
    const gift = $('ded-gift').value.trim();
    if (!name || !facts || !gift) {
      $('talk-error').textContent = 'Нужны имя, факты и подарок.';
      $('talk-error').hidden = false;
      return;
    }
    $('talk-error').hidden = true;
    this.#stopPreview();
    $('talk-stage').hidden = false;
    this.#view.start('Дед Мороз');
    this.#busy(true);
    const pending = this.#ded.start({ name, facts, gift, voice: $('ded-voice').value });
    this.#ready();
    try {
      await pending;
    } catch {
      // DedCall already reported this through onFail.
    }
    if (!this.#ded.running) {
      this.#view.stop();
      this.#status('');
      this.#busy(false);
    }
    this.#ready();
  }

  /** Ends the call and leaves the stage as it was. */
  async #hangUp() {
    await this.#ded.stop();
    this.#view.stop();
    this.#status('');
    this.#busy(false);
    $('talk-error').hidden = true;
    this.#ready();
  }

  /** Ends a call that is starting or going on, without waiting for the server. */
  #end() {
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
}
