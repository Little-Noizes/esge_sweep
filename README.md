# ESGE — E-LAB SweepSine GEnerator
live @ https://sweep-sine-and-inversefilter.streamlit.app/

A small Streamlit app that generates Farina exponential (logarithmic) sine
sweeps and their matched inverse filter, for impulse response measurement
(room acoustics, loudspeaker/system response, etc.).

## Method

Based on Farina, A. (2000), *"Simultaneous measurement of impulse response
and distortion with a swept-sine technique"*, AES 108th Convention, Paris.

- **Sweep**: `x(t) = sin( (2*pi*f1*T / R) * (exp(t*R/T) - 1) )`, `R = ln(f2/f1)`.
  Instantaneous frequency grows exponentially from `f1` to `f2` over the
  sweep duration `T`.
- **Inverse filter**: the time-reversed sweep, amplitude-shaped by
  `exp(-t*R/T)`. This corrects for the sweep's inherent -3 dB/octave
  spectral tilt (equal time per octave → falling energy per Hz at higher
  frequencies), so that convolving the sweep with this filter collapses it
  to an impulse. Always generated at full digital scale, independent of the
  sweep's playback amplitude — it's a deconvolution kernel, not something
  you play back, so tying its level to the sweep's amplitude would just
  rescale every measurement by whatever playback level was chosen.

To measure an impulse response: play the generated sweep through the system
under test, record the response, then convolve the recording with the
inverse filter. Normalise/calibrate the result against a known reference
before drawing any measurement conclusions — this tool generates the
stimulus signals only, it does not calibrate or certify a measurement.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Scope

This is a core implementation: sweep frequency range, duration, amplitude,
sample rate, bit depth (16/24-bit PCM or 32-bit float), channels, fade-out,
and tail silence (needed to capture the decay/reverberation tail before
deconvolution). It does not include linear/pink sweep variants, repetition
averaging with level variation, or a control-pulse track.
