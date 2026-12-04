/** Small synthesized UI cues and an opt-in browser voice. No audio files or network calls. */
export class OperationsAudio {
  constructor() {
    this.context = null;
    this.enabled = false;
    this.voiceEnabled = false;
    this.ambient = [];
    this.ambientGain = null;
  }

  async enable() {
    const Audio = window.AudioContext || window.webkitAudioContext;
    if (!Audio) return false;
    if (!this.context) this.context = new Audio();
    try { await this.context.resume(); } catch (_) { return false; }
    this.enabled = true;
    this.cue('activate');
    return true;
  }

  mute() {
    this.enabled = false;
    this.stopAmbient();
    window.speechSynthesis?.cancel();
  }

  cue(kind) {
    if (!this.enabled || !this.context) return;
    const context = this.context;
    const now = context.currentTime;
    const patterns = {
      activate: [[420, 660, .12], [760, 1020, .16]],
      tap: [[620, 480, .055]],
      received: [[590, 690, .09], [780, 900, .11]],
      applied: [[350, 520, .13]],
      success: [[480, 610, .1], [610, 810, .13], [810, 1010, .16]],
      failed: [[370, 260, .17]],
    };
    let offset = 0;
    for (const [start, end, duration] of patterns[kind] || patterns.tap) {
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.type = kind === 'failed' ? 'triangle' : 'sine';
      oscillator.frequency.setValueAtTime(start, now + offset);
      oscillator.frequency.exponentialRampToValueAtTime(end, now + offset + duration);
      gain.gain.setValueAtTime(.0001, now + offset);
      gain.gain.exponentialRampToValueAtTime(.035, now + offset + .012);
      gain.gain.exponentialRampToValueAtTime(.0001, now + offset + duration);
      oscillator.connect(gain).connect(context.destination);
      oscillator.start(now + offset);
      oscillator.stop(now + offset + duration + .02);
      offset += duration * .75;
    }
  }

  startAmbient() {
    if (!this.enabled || !this.context || this.ambientGain) return;
    const context = this.context;
    const output = context.createGain();
    output.gain.setValueAtTime(0, context.currentTime);
    output.gain.linearRampToValueAtTime(.012, context.currentTime + .6);
    output.connect(context.destination);
    const hum = context.createOscillator();
    hum.type = 'sine';
    hum.frequency.value = 55;
    hum.connect(output);
    hum.start();
    const buffer = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * .22;
    const noise = context.createBufferSource();
    noise.buffer = buffer;
    noise.loop = true;
    const lowpass = context.createBiquadFilter();
    lowpass.type = 'lowpass';
    lowpass.frequency.value = 220;
    noise.connect(lowpass).connect(output);
    noise.start();
    this.ambient = [hum, noise];
    this.ambientGain = output;
  }

  stopAmbient() {
    if (!this.ambientGain || !this.context) return;
    const output = this.ambientGain;
    const now = this.context.currentTime;
    output.gain.cancelScheduledValues(now);
    output.gain.setValueAtTime(output.gain.value, now);
    output.gain.linearRampToValueAtTime(0, now + .25);
    for (const source of this.ambient) {
      try { source.stop(now + .28); } catch (_) { /* already stopped */ }
    }
    this.ambient = [];
    this.ambientGain = null;
  }

  setVoice(enabled, text = '') {
    this.voiceEnabled = enabled && 'speechSynthesis' in window;
    if (!this.voiceEnabled) window.speechSynthesis?.cancel();
    else if (text) this.speak(text);
    return this.voiceEnabled;
  }

  speak(text) {
    if (!this.voiceEnabled || !text || !('SpeechSynthesisUtterance' in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    const voices = window.speechSynthesis.getVoices();
    utterance.voice = voices.find(voice => voice.lang?.toLowerCase().startsWith('en-in'))
      || voices.find(voice => voice.lang?.toLowerCase().startsWith('en')) || null;
    utterance.rate = .95;
    utterance.pitch = .95;
    utterance.volume = .7;
    window.speechSynthesis.speak(utterance);
  }
}
