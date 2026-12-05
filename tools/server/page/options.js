// The fields of a model's request options, built from its information as speech info --json gives it: each option's
// type, whether it is required, its default, its range and its choices. The common options are shown and the rest are
// folded away; an option the model checks but does not steer by has no field, and a field left as it came sends
// nothing, so that the default applies: the model's own, or the one the server was started with. A text field starts
// with its default, so that emptying it sends the empty text in place of a default the server was started with.

import { languageName } from './languages.js';

const COMMON = new Set(['voice', 'language', 'speed', 'seed', 'instructions', 'prompt', 'name', 'persona', 'speak_first']);
const LONG = new Set(['instructions', 'prompt', 'persona']);
/** A bound at or past which a range says nothing a user needs: the largest int32 and 2^53 - 1 among them. */
const UNBOUNDED = 1e6;
let fieldCount = 0;

const LABELS = {
  voice: 'Голос',
  language: 'Язык',
  speed: 'Скорость',
  seed: 'Зерно',
  instructions: 'Как говорить',
  prompt: 'Подсказка',
  name: 'Имя',
  persona: 'Кто говорит',
  speak_first: 'Начинает сам',
};

function label(name) {
  return LABELS[name] || name[0].toUpperCase() + name.slice(1).replaceAll('_', ' ');
}

/** The range of a number as a user reads it: "0 to 1", "1 or more", "above 0", or nothing for one without bounds. */
function range(option) {
  const low = option.minimum ?? option.exclusive_minimum;
  const high = option.maximum ?? option.exclusive_maximum;
  const hasLow = low !== undefined && Math.abs(low) < UNBOUNDED;
  const hasHigh = high !== undefined && Math.abs(high) < UNBOUNDED;
  const above = option.exclusive_minimum !== undefined;
  if (hasLow && hasHigh) return above ? `больше ${low}, до ${high}` : `от ${low} до ${high}`;
  if (hasLow) return above ? `больше ${low}` : `от ${low} и больше`;
  if (hasHigh) return `до ${high}`;
  return '';
}

/**
 * A held model's information with the defaults the server was started with in place of the model's own, so that each
 * field shows, and leaves to the server, the default a request without it gets; the model's own stays as `own`, which
 * a choice of the model's own default that is not among its choices, such as a language's auto, still offers.
 */
export function withServerDefaults(held) {
  const defaults = held.defaults ?? {};
  const options = held.model.options.map((o) =>
    o.name in defaults ? { ...o, default: defaults[o.name], own: o.default, server: true } : o);
  return { ...held.model, options };
}

function hint(option) {
  if (option.name === 'seed' && !option.server) return 'если пусто, зерно новое на каждый запрос';
  const parts = [];
  const shown = option.default !== undefined && (option.type === 'int' || option.type === 'float');
  if (shown) parts.push(`по умолчанию ${option.default}${option.server ? ', задано при запуске' : ''}`);
  else if (option.server) parts.push('значение задано при запуске');
  if (option.type === 'int' || option.type === 'float') parts.push(range(option));
  return parts.filter(Boolean).join(', ');
}

export class OptionForm {
  #fields = new Map();
  #voiceChosen = false;

  /**
   * Builds the fields of `info`'s options into `visible`, and the uncommon ones into `more`, the folded part, which is
   * hidden when it holds none; `only`, when given, names the options to build, those the endpoint's form takes, which
   * all go into `visible`.
   */
  constructor(info, visible, more = null, only = null) {
    visible.replaceChildren();
    more?.replaceChildren();
    for (const option of info.options) {
      if (!option.steers || (only && !only.has(option.name))) continue;
      const field = this.#build(option, info);
      this.#fields.set(option.name, field);
      (more && !COMMON.has(option.name) ? more : visible).append(field.element);
    }
    if (more) more.closest('details').hidden = more.children.length === 0;
  }

  #build(option, info) {
    const id = `option-${option.name}-${++fieldCount}`;
    const element = document.createElement('div');
    element.className = 'field';
    const caption = document.createElement('label');
    caption.htmlFor = id;
    caption.textContent = label(option.name);
    const help = document.createElement('p');
    help.className = 'hint';
    help.id = `${id}-hint`;
    help.textContent = hint(option);
    const error = document.createElement('p');
    error.className = 'error';
    error.id = `${id}-error`;
    error.hidden = true;

    let input;
    if (option.type === 'bool') {
      input = document.createElement('input');
      input.type = 'checkbox';
      input.checked = option.default ?? false;
      element.classList.add('check');
    } else if (option.name === 'voice') {
      input = this.#voices(option, info, help);
      element.classList.add('wide');
    } else if (option.choices) {
      input = document.createElement('select');
      if (!option.required) input.append(new Option(option.default !== undefined ? `Как у модели (${this.#choiceText(option, option.default)})` : 'Как у модели', ''));
      if (option.server && option.own !== undefined && !option.choices.includes(option.own)) {
        input.append(new Option(this.#choiceText(option, option.own), option.own));
      }
      for (const choice of option.choices) input.append(new Option(this.#choiceText(option, choice), choice));
      if (option.name === 'language') element.classList.add('wide');
    } else if (option.type === 'int' || option.type === 'float') {
      input = document.createElement('input');
      input.type = 'number';
      input.inputMode = option.type === 'int' ? 'numeric' : 'decimal';
      input.step = option.type === 'int' ? '1' : 'any';
      if (option.minimum !== undefined) input.min = option.minimum;
      if (option.maximum !== undefined && option.maximum < UNBOUNDED) input.max = option.maximum;
    } else {
      input = document.createElement(LONG.has(option.name) ? 'textarea' : 'input');
      if (LONG.has(option.name)) {
        input.rows = 2;
        element.classList.add('wide');
      }
      input.value = option.default ?? '';
    }
    input.id = id;
    input.name = option.name;
    input.setAttribute('aria-describedby', `${help.id} ${error.id}`);
    if (option.type === 'bool') element.append(input, caption, error);
    else element.append(caption, input, help, error);
    return { option, input, error, element };
  }

  #choiceText(option, choice) {
    return option.name === 'language' && choice !== 'auto' ? languageName(choice) : choice;
  }

  /** The voices, grouped by their language, with the chosen one's description below them. */
  #voices(option, info, help) {
    const select = document.createElement('select');
    const voices = new Map((info.voices ?? []).map((v) => [v.name, v]));
    if (option.choices.length === 0) {
      select.append(new Option('Голоса пока нет', ''));
      select.disabled = true;
    }
    const female = new Set(['serena', 'vivian', 'sohee', 'ono_anna', 'kseniya', 'baya', 'xenia']);
    const groups = new Map();
    for (const choice of option.choices) {
      const voice = voices.get(choice);
      if (female.has(choice) || voice?.gender === 'female') continue;
      const language = voice?.language ?? '';
      if (!groups.has(language)) groups.set(language, []);
      groups.get(language).push(choice);
    }
    const ordered = [...groups.keys()].sort((a, b) => (a && b ? languageName(a).localeCompare(languageName(b), 'en') : a ? 1 : -1));
    for (const language of ordered) {
      const parent = language ? Object.assign(document.createElement('optgroup'), { label: languageName(language) }) : select;
      for (const choice of groups.get(language)) parent.append(new Option(choice, choice));
      if (parent !== select) select.append(parent);
    }
    // The description says what the name does not: the voice's character, and its gender where the model gives one.
    const describe = () => {
      const fromCatalog = select.selectedOptions[0]?.dataset.hint;
      if (fromCatalog) {
        help.textContent = fromCatalog;
        return;
      }
      const voice = voices.get(select.value);
      const none = option.choices.length === 0 && info.voice_recordings ? 'Соберите его из записи ниже.' : '';
      help.textContent = voice ? voice.description || voice.gender : none;
    };
    select.addEventListener('change', (event) => {
      describe();
      this.#showFieldsForVoice(select.value);
      if (event.isTrusted) this.#voiceChosen = true;
    });
    const present = new Set([...select.options].map((item) => item.value));
    if (!present.size && option.choices.length) {
      select.append(new Option('Мужского голоса нет', ''));
      select.disabled = true;
    } else if (present.has(option.default)) {
      select.value = option.default;
    } else if (present.has('uncle_fu')) {
      select.value = 'uncle_fu';
    }
    // A voice the server was started with is kept as one the user chose, which the text's language does not replace.
    // A female default is not in the list, so it does not count as that choice.
    this.#voiceChosen = option.server === true && present.has(option.default);
    describe();
    this.voices = voices;
    // The call's catalog names the same speakers. Use those labels here, so the two tabs read alike.
    void this.#useCatalogLabels(select, help, describe);
    return select;
  }

  async #useCatalogLabels(select, help, describe) {
    try {
      const res = await fetch('/api/voices');
      if (!res.ok) return;
      const data = await res.json();
      const bySpeaker = new Map();
      for (const voice of data.voices || []) {
        if (typeof voice.id === 'string' && voice.id.startsWith('qwen:')) {
          bySpeaker.set(voice.id.slice('qwen:'.length), voice);
        }
      }
      for (const option of select.options) {
        const voice = bySpeaker.get(option.value);
        if (!voice) continue;
        option.textContent = voice.label;
        option.dataset.hint = voice.hint || '';
      }
      const chosen = bySpeaker.get(select.value);
      if (chosen?.hint) help.textContent = chosen.hint;
      else describe();
    } catch {
      // The model's own names stay when the call catalog is not on this server.
    }
  }

  /**
   * Adds the call catalog's Silero speakers to this voice field. speech.cpp's model does not have them, and the speak
   * tab is the one that can send those ids to the page server.
   */
  async addSileroVoices() {
    const field = this.#fields.get('voice');
    if (!field || field.input.tagName !== 'SELECT') return;
    try {
      const res = await fetch('/api/voices');
      if (!res.ok) return;
      const data = await res.json();
      const silero = (data.voices || []).filter((voice) => typeof voice.id === 'string' && voice.id.startsWith('silero:'));
      if (!silero.length) return;
      const select = field.input;
      const label = silero[0].group || 'Silero v5';
      let parent = [...select.querySelectorAll('optgroup')].find((group) => group.label === label);
      if (!parent) {
        parent = document.createElement('optgroup');
        parent.label = label;
        select.insertBefore(parent, select.firstChild);
      }
      const have = new Set([...select.options].map((option) => option.value));
      for (const voice of silero) {
        if (have.has(voice.id)) continue;
        const option = new Option(voice.label || voice.id, voice.id);
        option.dataset.hint = voice.hint || '';
        parent.append(option);
      }
      const placeholder = [...select.options].find((option) => option.value === '');
      if (placeholder && select.options.length > 1) placeholder.remove();
      if (select.options.length) select.disabled = false;
      this.#showFieldsForVoice(select.value);
    } catch {
      // The model's own voices stay when the call catalog is not on this server.
    }
  }

  /** Silero ignores the synthesis model's speed, seed, language and instructions, so those fields go away. */
  #showFieldsForVoice(voice) {
    const silero = typeof voice === 'string' && voice.startsWith('silero:');
    for (const name of ['language', 'speed', 'seed', 'instructions']) {
      const field = this.#fields.get(name);
      if (field) field.element.hidden = silero;
    }
  }

  /**
   * Chooses a voice of `language` for the text, unless the user chose one or the voice chosen is of that language
   * already.
   */
  suggestVoice(language) {
    const field = this.#fields.get('voice');
    if (!field || !language || this.#voiceChosen) return;
    if (this.voices.get(field.input.value)?.language === language) return;
    const match = [...this.voices.values()].find((v) => v.language === language && field.option.choices.includes(v.name));
    if (match) this.select('voice', match.name);
  }

  /** The values set, by option name and of the option's type, without the fields left as they came. */
  values() {
    const out = {};
    for (const [name, { option, input }] of this.#fields) {
      if (option.type === 'bool') {
        if (input.checked !== (option.default ?? false)) out[name] = input.checked;
      } else if (option.type === 'string' && !option.choices) {
        const value = input.value.trim() === '' ? '' : input.value;
        if (value !== (option.default ?? '')) out[name] = value;
      } else if (input.value.trim() !== '') {
        out[name] = option.type === 'int' || option.type === 'float' ? Number(input.value) : input.value;
      }
    }
    return out;
  }

  /** Sets the fields to `values`, as values() gave them, where the option and the choice are still there. */
  restore(values) {
    for (const [name, value] of Object.entries(values)) {
      const field = this.#fields.get(name);
      if (!field) continue;
      if (field.option.type === 'bool') field.input.checked = value;
      else if (!field.option.choices || field.option.choices.includes(value) || [...field.input.options].some((option) => option.value === value)) {
        field.input.value = value;
      }
      field.input.dispatchEvent(new Event('change'));
    }
  }

  select(name, value) {
    this.restore({ [name]: value });
  }

  /** Shows a failure at the field of the option it names, and returns whether there is one. */
  showError(name, message) {
    const field = this.#fields.get(name);
    if (!field) return false;
    field.error.textContent = message;
    field.error.hidden = false;
    field.input.setAttribute('aria-invalid', 'true');
    field.element.closest('details')?.setAttribute('open', '');
    field.input.focus();
    return true;
  }

  clearErrors() {
    for (const { input, error } of this.#fields.values()) {
      error.hidden = true;
      input.removeAttribute('aria-invalid');
    }
  }
}
