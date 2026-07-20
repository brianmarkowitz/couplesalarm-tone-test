#!/usr/bin/env python3
"""Render the new-method Couples Alarm sounds. Three different mechanisms —
not envelope variations of the band texture:

  voice   Noise-vocoded real speech. A recorded phrase ("Wake up. Wake up.
          It's time to get up.") is split into four low-frequency analysis
          bands; each band's amplitude envelope re-excites a narrowband noise
          carrier inside the target band. This is the cochlear-implant
          principle: speech stays recognizable from a handful of band
          envelopes. The whisper of a voice, physically absent below the band.

  duet    Cochlear difference melody. Two pure tones, f1 and f1+delta, both
          inside the target band. The ear's own nonlinearity generates a
          faint real tone at delta Hz (Tartini tone), so a low arpeggio forms
          *inside the listener's cochlea*. No energy at the melody
          frequencies exists in the air. Needs moderate-to-good volume; only
          someone who can transduce the band gets the melody.

  orbit   Spatial motion (STEREO). The band texture slowly circles between
          left and right with an accelerating orbit. Salience comes from the
          auditory motion detectors, not from spectrum or envelope tricks.
          Needs stereo playback (headphones or the phone's two speakers).

Rendered 16-bit 48 kHz WAV (voice/duet mono, orbit stereo), peak -1 dBFS.
Deterministic. Requires wakeup-source.wav (22.05 kHz mono TTS phrase).

Usage:  render-new-methods.py [outdir]          # default ./audio
"""

import sys
import wave
import zlib
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
SECONDS = 12.0
FREQUENCIES = [10_000, 11_000, 12_000, 13_000, 14_000, 14_500, 15_000]
SEED = 0xD1FF
SOURCE = Path(__file__).parent / "wakeup-source.wav"

# Vocoder geometry. Analysis bands cover the speech range; each drives a
# narrowband noise carrier at center + offset. Worst-case sideband spread is
# offset 300 + noise half-width 60 + envelope bandwidth 160 = 520 Hz.
ANALYSIS_BANDS = [(100, 500), (500, 1100), (1100, 2200), (2200, 4200)]
CARRIER_OFFSETS = [-300.0, -100.0, 100.0, 300.0]
ENVELOPE_CUTOFF = 160.0
PHRASE_STARTS = [0.4, 4.2, 8.0]
PHRASE_LEVELS = [0.6, 0.8, 1.0]

# Difference melody: C-E-G-C major arpeggio as deltas. f2 never exceeds
# center + 323 Hz, so a partner who hears the band hears both tones.
DUET_F1_OFFSET = -200.0
DUET_MELODY = [262.0, 330.0, 392.0, 523.0]
DUET_NOTE = 0.5
DUET_GAP = 0.1


def raised_cosine(x):
    x = np.clip(x, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


def fft_bandpass(signal, sample_rate, low, high):
    spectrum = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)
    spectrum[(frequencies < low) | (frequencies > high)] = 0.0
    return np.fft.irfft(spectrum, len(signal))


def envelope_of(signal, sample_rate):
    """Hilbert envelope, low-passed to ENVELOPE_CUTOFF."""
    spectrum = np.fft.fft(signal)
    weights = np.zeros(len(signal))
    weights[0] = 1.0
    half = len(signal) // 2
    weights[1:half] = 2.0
    if len(signal) % 2 == 0:
        weights[half] = 1.0
    analytic = np.fft.ifft(spectrum * weights)
    return fft_bandpass(np.abs(analytic), sample_rate, 0.0, ENVELOPE_CUTOFF).clip(0.0)


def narrow_noise(t, center_hz, rng, half_width=60.0, partials=12):
    noise = np.zeros_like(t)
    for _ in range(partials):
        frequency = center_hz + rng.uniform(-half_width, half_width)
        noise += rng.uniform(0.7, 1.0) * np.sin(
            2.0 * np.pi * frequency * t + rng.uniform(0.0, 2.0 * np.pi)
        )
    return noise / np.max(np.abs(noise))


def load_source():
    with wave.open(str(SOURCE)) as handle:
        rate = handle.getframerate()
        data = np.frombuffer(handle.readframes(handle.getnframes()), "<i2")
    data = data.astype(float) / 32768.0
    duration = len(data) / rate
    grid = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
    return np.interp(grid, np.arange(len(data)) / rate, data)


def phrase_envelopes():
    """Per-band envelopes of the spoken phrase, normalized and compressed."""
    speech = load_source()
    envelopes = []
    for low, high in ANALYSIS_BANDS:
        band = fft_bandpass(speech, SAMPLE_RATE, low, high)
        env = envelope_of(band, SAMPLE_RATE)
        env /= env.max()
        env = env ** 0.65                        # compression aids intelligibility
        env *= raised_cosine(env / 0.12)         # soft-gate the pauses
        # Final low-pass AFTER the nonlinearities so the envelope bandwidth
        # (and thus the sideband spread) stays strictly bounded.
        env = fft_bandpass(env, SAMPLE_RATE, 0.0, ENVELOPE_CUTOFF).clip(0.0)
        envelopes.append(env)
    return envelopes


def render_voice(t, center_hz, rng, envelopes):
    signal = np.zeros_like(t)
    carriers = [
        narrow_noise(t, center_hz + offset, rng) for offset in CARRIER_OFFSETS
    ]
    for start, level in zip(PHRASE_STARTS, PHRASE_LEVELS):
        begin = int(start * SAMPLE_RATE)
        for env, carrier in zip(envelopes, carriers):
            stop = min(begin + len(env), len(t))
            signal[begin:stop] += level * env[: stop - begin] * carrier[begin:stop]
    return signal


def render_duet(t, center_hz, rng):
    f1 = center_hz + DUET_F1_OFFSET
    signal = np.zeros_like(t)
    step = DUET_NOTE + DUET_GAP
    now = 0.3
    note_index = 0
    while now + DUET_NOTE < float(t[-1]):
        delta = DUET_MELODY[note_index % len(DUET_MELODY)]
        local = (t - now) / DUET_NOTE
        gate = np.where(
            (local >= 0.0) & (local <= 1.0),
            np.minimum(raised_cosine(local / 0.16), raised_cosine((1.0 - local) / 0.16)),
            0.0,
        )
        level = np.interp(now, [0.0, SECONDS], [0.7, 1.0])
        signal += level * gate * (
            np.sin(2.0 * np.pi * f1 * t)
            + np.sin(2.0 * np.pi * (f1 + delta) * t + 0.7)
        )
        now += step
        note_index += 1
    return signal


def render_orbit(t, center_hz, rng):
    texture = narrow_noise(t, center_hz, rng, half_width=100.0, partials=38)
    breathing = 0.55 + 0.45 * np.sin(2.0 * np.pi * t / 3.0)
    orbit_rate = np.interp(t, [0.0, SECONDS], [0.15, 0.5])
    orbit_phase = 2.0 * np.pi * np.cumsum(orbit_rate) / SAMPLE_RATE
    pan = 0.5 * (1.0 + np.sin(orbit_phase))          # 0 = left, 1 = right
    theta = pan * np.pi / 2.0
    mono = texture * breathing * np.interp(t, [0.0, SECONDS], [0.7, 1.0])
    return np.stack([mono * np.cos(theta), mono * np.sin(theta)], axis=1)


def finalize(signal):
    fade_in = int(0.02 * SAMPLE_RATE)
    fade_out = int(0.05 * SAMPLE_RATE)
    ramp_in = np.linspace(0, 1, fade_in)
    ramp_out = np.linspace(1, 0, fade_out)
    if signal.ndim == 2:
        ramp_in = ramp_in[:, None]
        ramp_out = ramp_out[:, None]
    signal[:fade_in] *= ramp_in
    signal[-fade_out:] *= ramp_out
    return signal * (0.891 / np.max(np.abs(signal)))


def audit(signal, center_hz):
    mono = signal.mean(axis=1) if signal.ndim == 2 else signal
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    frequencies = np.fft.rfftfreq(len(mono), 1.0 / SAMPLE_RATE)
    total = spectrum[1:].sum()

    def db(x):
        return 10.0 * np.log10(max(x, 1e-30))

    return {
        "outside_1k": db(spectrum[np.abs(frequencies - center_hz) > 1000.0].sum() / total),
        "below_10k": db(spectrum[frequencies < 10_000.0].sum() / total),
    }


def write_wav(path, signal):
    channels = 1 if signal.ndim == 1 else signal.shape[1]
    data = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(data.tobytes())


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "audio")
    outdir.mkdir(exist_ok=True)
    t = np.arange(int(SAMPLE_RATE * SECONDS)) / SAMPLE_RATE
    envelopes = phrase_envelopes()
    renderers = {
        "voice": lambda t, hz, rng: render_voice(t, hz, rng, envelopes),
        "duet": render_duet,
        "orbit": render_orbit,
    }
    print(f"{'file':<24} {'outside +/-1k':>14} {'below 10k':>10}")
    for name, renderer in renderers.items():
        for center_hz in FREQUENCIES:
            rng = np.random.default_rng(SEED + zlib.crc32(name.encode()))
            signal = finalize(renderer(t, float(center_hz), rng))
            path = outdir / f"{name}-{center_hz}hz.wav"
            write_wav(path, signal)
            numbers = audit(signal, center_hz)
            print(f"{path.name:<24} {numbers['outside_1k']:>11.1f} dB {numbers['below_10k']:>7.1f} dB")


if __name__ == "__main__":
    main()
