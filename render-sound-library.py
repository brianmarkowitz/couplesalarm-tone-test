#!/usr/bin/env python3
"""Render the Couples Alarm sound library: every sound type at every ladder frequency.

Two families, one constraint. Every sound keeps all spectral energy within a few
hundred Hz of the chosen center frequency, so a 14,500 Hz render is physically
absent below ~14 kHz while a 10,000 Hz render of the same design is fully audible
to someone whose hearing tops out near 10-11 kHz.

Family 1 — continuous phantom textures (kept from the v1 favorite):
  breathing   soft swells of band-locked air; the gentlest possible onset
  purr        28 Hz envelope flutter -> perceived low motor purr
  heartbeat   100 Hz phantom hum gated as a lub-dub
  favorite    the saved v2 alarm: breathing -> purr -> accelerating heartbeat
              (the painful siren phase from v1 is gone)

Family 2 — event-based sounds (the "totally different" attempt):
  rain        individual droplet pings, sparse shower thickening to a downpour
  crickets    chirp trains built like real cricket stridulation (pulse groups)
  knock       door-knock triplets with a phantom low thump in each knock
  beacon      three pure carriers a few Hz apart; slow beating throb, the
              spectrally tightest sound possible (sidebands < +/-4 Hz)

Rendered mono 16-bit 48 kHz WAV, peak -1 dBFS. Deterministic (fixed seeds).

Usage:  render-sound-library.py [outdir]        # default ./audio
"""

import sys
import wave
import zlib
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
BAND_HALF_WIDTH = 100.0
PARTIAL_COUNT = 38
FREQUENCIES = [10_000, 11_000, 12_000, 13_000, 14_000, 14_500, 15_000]
SEED = 0xC0FFEE


def raised_cosine(x):
    x = np.clip(x, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


def swell_train(t, start, end, period, rise_share=0.5):
    local = t - start
    phase = (local % period) / period
    shaped = np.where(
        phase < rise_share,
        raised_cosine(phase / rise_share),
        raised_cosine((1.0 - phase) / (1.0 - rise_share)),
    )
    return np.where((t >= start) & (t < end), shaped, 0.0)


def window(t, start, end, edge=0.35):
    rise = raised_cosine((t - start) / edge)
    fall = raised_cosine((end - t) / edge)
    return np.where((t >= start) & (t <= end), np.minimum(rise, fall), 0.0)


def band_texture(t, center_hz, rng):
    """38 random-phase partials within +/-100 Hz: fused 'air', nothing outside."""
    texture = np.zeros_like(t)
    for _ in range(PARTIAL_COUNT):
        frequency = center_hz + rng.uniform(-BAND_HALF_WIDTH, BAND_HALF_WIDTH)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        texture += rng.uniform(0.6, 1.0) * np.sin(2.0 * np.pi * frequency * t + phase)
    return texture / np.max(np.abs(texture))


def burst(t, onset, attack, decay, freq, phase=0.0):
    """One band-limited ping: raised-cosine attack, exponential decay."""
    local = t - onset
    env = np.where(
        local < 0,
        0.0,
        np.where(
            local < attack,
            raised_cosine(local / attack),
            np.exp(-(local - attack) / decay),
        ),
    )
    env = np.where(local > attack + 6.0 * decay, 0.0, env)
    return env * np.sin(2.0 * np.pi * freq * t + phase)


# --- Family 1: continuous phantom textures ---------------------------------

def render_breathing(t, center_hz, rng):
    texture = band_texture(t, center_hz, rng)
    envelope = swell_train(t, 0.0, t[-1] + 1, 2.0)
    level = np.interp(t, [0.0, 4.0, 12.0], [0.55, 0.8, 1.0])
    return texture * envelope * level


def render_purr(t, center_hz, rng):
    texture = band_texture(t, center_hz, rng)
    purr = 0.55 + 0.30 * np.cos(2.0 * np.pi * 28.0 * t) \
                + 0.15 * np.cos(2.0 * np.pi * 56.0 * t)
    envelope = swell_train(t, 0.0, t[-1] + 1, 1.5, rise_share=0.45) * purr
    level = np.interp(t, [0.0, 4.0, 12.0], [0.6, 0.85, 1.0])
    return texture * envelope * level


def heartbeat_gate(t, period_fn, lub=0.14, dub=0.11, gap=0.26):
    gate = np.zeros_like(t)
    beat = 0.0
    while beat < t[-1]:
        for offset, width, gain in ((0.0, lub, 1.0), (gap, dub, 0.75)):
            begin = beat + offset
            local = (t - begin) / width
            pulse = np.where(
                (local >= 0) & (local <= 1),
                gain * 0.5 * (1.0 - np.cos(2.0 * np.pi * local)),
                0.0,
            )
            gate = np.maximum(gate, pulse)
        beat += period_fn(beat)
    return gate


def render_heartbeat(t, center_hz, rng):
    texture = band_texture(t, center_hz, rng)
    hum = 0.55 + 0.45 * np.cos(2.0 * np.pi * 100.0 * t)
    gate = heartbeat_gate(t, lambda _: 0.82)
    level = np.interp(t, [0.0, 4.0, 12.0], [0.6, 0.85, 1.0])
    return texture * gate * hum * level


def render_favorite(t, center_hz, rng):
    """The saved alarm, v2: breathing -> purr -> heartbeat that accelerates.

    Same arc as v1 but the siren phase is replaced by the heartbeat speeding
    up 0.82 s -> 0.58 s per beat, which reads as urgency without pain.
    """
    texture = band_texture(t, center_hz, rng)

    breathing = swell_train(t, 0.0, 8.0, 2.0)

    purr = 0.55 + 0.30 * np.cos(2.0 * np.pi * 28.0 * t) \
                + 0.15 * np.cos(2.0 * np.pi * 56.0 * t)
    phase2 = swell_train(t, 8.0, 16.0, 1.5, rise_share=0.45) * purr

    hum = 0.55 + 0.45 * np.cos(2.0 * np.pi * 100.0 * t)
    accelerating = heartbeat_gate(
        t, lambda beat: float(np.interp(beat, [16.0, 24.0], [0.82, 0.58]))
    )
    phase3 = np.where(t >= 16.0, accelerating, 0.0) * hum

    envelope = (
        breathing * window(t, 0.0, 8.15)
        + phase2 * window(t, 7.95, 16.15)
        + phase3 * window(t, 15.95, t[-1] + 0.01)
    )
    level = np.interp(t, [0.0, 8.0, 16.0, 24.0], [0.30, 0.55, 0.8, 1.0])
    return texture * envelope * level


# --- Family 2: event-based sounds ------------------------------------------

def render_rain(t, center_hz, rng):
    """Droplet pings, Poisson-timed, sparse shower -> downpour."""
    duration = float(t[-1])
    signal = np.zeros_like(t)
    now = 0.3
    while now < duration - 0.3:
        density = np.interp(now, [0.0, duration], [1.5, 11.0])  # drops per second
        now += rng.exponential(1.0 / density)
        freq = center_hz + rng.uniform(-150.0, 150.0)
        decay = rng.uniform(0.04, 0.16)
        amp = rng.uniform(0.25, 1.0)
        signal += amp * burst(t, now, 0.004, decay, freq, rng.uniform(0, 2 * np.pi))
    level = np.interp(t, [0.0, duration], [0.8, 1.0])
    return signal * level


def render_crickets(t, center_hz, rng):
    """Cricket stridulation: chirps of 4-5 pulses at ~24 Hz, two then three voices."""
    duration = float(t[-1])
    signal = np.zeros_like(t)
    voices = [
        {"detune": -80.0, "start": 0.2, "gap": (0.55, 0.85), "amp": 1.0},
        {"detune": 60.0, "start": 0.55, "gap": (0.7, 1.05), "amp": 0.8},
        {"detune": 140.0, "start": duration * 0.55, "gap": (0.45, 0.7), "amp": 0.9},
    ]
    for voice in voices:
        freq = center_hz + voice["detune"]
        now = voice["start"]
        while now < duration - 0.4:
            pulses = rng.integers(4, 6)
            for pulse_index in range(pulses):
                onset = now + pulse_index / 24.0
                signal += voice["amp"] * 0.9 * burst(
                    t, onset, 0.006, 0.012, freq, rng.uniform(0, 2 * np.pi)
                )
            now += pulses / 24.0 + rng.uniform(*voice["gap"])
    return signal


def render_knock(t, center_hz, rng):
    """Door-knock triplets. A decaying 70 Hz envelope oscillation inside each
    knock produces the phantom low 'thump' of knuckle on wood."""
    duration = float(t[-1])
    signal = np.zeros_like(t)
    group_start = 0.5
    group_index = 0
    while group_start < duration - 1.2:
        knocks = 3 if group_index % 2 == 0 else 4
        for knock_index in range(knocks):
            onset = group_start + knock_index * 0.28
            local = t - onset
            body = np.where(
                local < 0,
                0.0,
                np.where(
                    local < 0.004,
                    raised_cosine(local / 0.004),
                    np.exp(-(local - 0.004) / 0.07),
                ),
            )
            body = np.where(local > 0.5, 0.0, body)
            thump = 0.45 + 0.55 * np.cos(2.0 * np.pi * 70.0 * np.maximum(local, 0.0))
            freq = center_hz + rng.uniform(-60.0, 60.0)
            signal += body * thump * np.sin(2.0 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
        group_start += knocks * 0.28 + 1.4
        group_index += 1
    level = np.interp(t, [0.0, duration], [0.85, 1.0])
    return signal * level


def render_beacon(t, center_hz, rng):
    """Three pure carriers 2-3 Hz apart: a slow beating throb. Nothing exists
    outside center +/- 4 Hz — the tightest spectrum physically possible."""
    signal = (
        1.0 * np.sin(2.0 * np.pi * (center_hz - 2.2) * t)
        + 0.9 * np.sin(2.0 * np.pi * center_hz * t + 1.3)
        + 0.8 * np.sin(2.0 * np.pi * (center_hz + 3.1) * t + 2.6)
    )
    swells = 0.35 + 0.65 * swell_train(t, 0.0, t[-1] + 1, 6.0, rise_share=0.6)
    level = np.interp(t, [0.0, 6.0, 12.0], [0.6, 0.85, 1.0])
    return signal * swells * level


SOUNDS = {
    "breathing": (render_breathing, 12.0),
    "purr": (render_purr, 12.0),
    "heartbeat": (render_heartbeat, 12.0),
    "favorite": (render_favorite, 24.0),
    "rain": (render_rain, 12.0),
    "crickets": (render_crickets, 12.0),
    "knock": (render_knock, 12.0),
    "beacon": (render_beacon, 12.0),
}


def finalize(signal):
    fade_in = int(0.02 * SAMPLE_RATE)
    fade_out = int(0.05 * SAMPLE_RATE)
    signal[:fade_in] *= np.linspace(0, 1, fade_in)
    signal[-fade_out:] *= np.linspace(1, 0, fade_out)
    return signal * (0.891 / np.max(np.abs(signal)))  # peak -1 dBFS


def audit(signal, center_hz):
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    frequencies = np.fft.rfftfreq(len(signal), 1.0 / SAMPLE_RATE)
    total = spectrum[1:].sum()

    def db(x):
        return 10.0 * np.log10(max(x, 1e-30))

    return {
        "outside_1k": db(spectrum[np.abs(frequencies - center_hz) > 1000.0].sum() / total),
        "below_10k": db(spectrum[frequencies < 10_000.0].sum() / total),
    }


def write_wav(path, signal):
    data = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(data.tobytes())


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "audio")
    outdir.mkdir(exist_ok=True)
    print(f"{'file':<32} {'outside +/-1k':>14} {'below 10k':>10}")
    for name, (renderer, seconds) in SOUNDS.items():
        for center_hz in FREQUENCIES:
            t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
            rng = np.random.default_rng(SEED + zlib.crc32(name.encode()))
            signal = finalize(renderer(t, float(center_hz), rng))
            path = outdir / f"{name}-{center_hz}hz.wav"
            write_wav(path, signal)
            numbers = audit(signal, center_hz)
            print(f"{path.name:<32} {numbers['outside_1k']:>11.1f} dB {numbers['below_10k']:>7.1f} dB")


if __name__ == "__main__":
    main()
