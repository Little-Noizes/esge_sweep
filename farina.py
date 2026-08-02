"""
Farina exponential sine sweep and matched inverse filter.

Reference: Farina, A. (2000), "Simultaneous measurement of impulse response
and distortion with a swept-sine technique", AES 108th Convention, Paris.

Sweep:
    x(t) = sin( (2*pi*f1*T / R) * (exp(t*R/T) - 1) ),  R = ln(f2/f1)
    Instantaneous frequency grows exponentially from f1 to f2 over T seconds.

Inverse filter:
    Time-reversed sweep, amplitude-shaped by exp(-t*R/T). This is the
    standard correction for the sweep's inherent -3 dB/octave spectral tilt
    (equal time per octave means falling energy per Hz at higher frequencies).
    Convolving the sweep with this filter collapses it to an impulse.

Note: the resulting impulse's absolute level depends on signal chain gain
(mic sensitivity, interface gain, etc.) as usual — normalise/calibrate the
deconvolved impulse response against a known reference before drawing any
measurement conclusions from it.
"""

import numpy as np


def exponential_sweep(f1, f2, duration, fs, amplitude=1.0, fade_out_ms=0.0):
    """Generate a Farina logarithmic (exponential) sine sweep.

    Args:
        f1: start frequency in Hz.
        f2: end frequency in Hz (must be > f1).
        duration: sweep length in seconds.
        fs: sample rate in Hz.
        amplitude: peak amplitude, 0-1.
        fade_out_ms: raised-cosine fade-out length in milliseconds, applied
            at the tail to avoid a click if the sweep doesn't end on a
            zero-crossing.

    Returns:
        1-D float64 numpy array.
    """
    _validate(f1, f2, duration, fs)

    n_samples = int(round(duration * fs))
    t = np.arange(n_samples) / fs
    R = np.log(f2 / f1)

    sweep = np.sin((2 * np.pi * f1 * duration / R) * (np.exp(t * R / duration) - 1))
    sweep *= amplitude

    _apply_fade_out(sweep, fs, fade_out_ms)
    return sweep


def inverse_filter(f1, f2, duration, fs, fade_out_ms=0.0):
    """Generate the matched inverse filter for a Farina exponential sweep.

    Convolving a recorded response to `exponential_sweep(...)` with this
    filter yields the (linear) impulse response of the system under test.

    Always generated at full digital scale (peak ~1.0), independent of the
    sweep's playback amplitude: the inverse filter is a deconvolution kernel,
    never played back, so tying its level to the sweep's amplitude would just
    rescale every measurement by whatever playback level was chosen and waste
    bit-depth resolution at lower amplitudes.
    """
    _validate(f1, f2, duration, fs)

    n_samples = int(round(duration * fs))
    t = np.arange(n_samples) / fs
    R = np.log(f2 / f1)

    sweep = np.sin((2 * np.pi * f1 * duration / R) * (np.exp(t * R / duration) - 1))
    envelope = np.exp(-t * R / duration)  # 1 -> f1/f2 over the duration

    inv = sweep[::-1] * envelope

    _apply_fade_out(inv, fs, fade_out_ms)
    return inv


def add_tail_silence(signal, fs, tail_s):
    """Append silence after the signal.

    Needed in practice so a recorded sweep captures the full decay
    (e.g. room reverberation tail) before deconvolution — without it the
    impulse response gets truncated.
    """
    if tail_s <= 0:
        return signal
    tail = np.zeros(int(round(tail_s * fs)), dtype=signal.dtype)
    return np.concatenate([signal, tail])


def _apply_fade_out(signal, fs, fade_out_ms):
    if not fade_out_ms or fade_out_ms <= 0:
        return signal
    n = signal.shape[0]
    n_fade = min(int(round(fade_out_ms / 1000 * fs)), n)
    if n_fade > 1:
        window = 0.5 * (1 - np.cos(np.pi * np.arange(n_fade) / (n_fade - 1)))
        signal[-n_fade:] *= window[::-1]
    return signal


def _validate(f1, f2, duration, fs):
    if f1 <= 0 or f2 <= 0:
        raise ValueError("f1 and f2 must be positive")
    if f2 <= f1:
        raise ValueError("f2 must be greater than f1")
    if duration <= 0:
        raise ValueError("duration must be positive")
    if fs <= 0:
        raise ValueError("fs must be positive")
    if f2 > fs / 2:
        raise ValueError(f"f2 ({f2} Hz) exceeds the Nyquist frequency for fs={fs} Hz")
