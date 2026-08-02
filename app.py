"""
ESGE - E-LAB SweepSine GEnerator

Streamlit app for generating Farina exponential sine sweeps and their
matched inverse filter, for impulse response measurement.
"""

import io
import zipfile

import numpy as np
import soundfile as sf
import streamlit as st

from farina import add_tail_silence, exponential_sweep, inverse_filter

BIT_DEPTH_SUBTYPES = {
    "16-bit PCM": "PCM_16",
    "24-bit PCM": "PCM_24",
    "32-bit float": "FLOAT",
}

st.set_page_config(page_title="ESGE - E-LAB SweepSine GEnerator", layout="centered")

st.title("ESGE")
st.caption("E-LAB SweepSine GEnerator — Farina exponential sine sweep + matched inverse filter")

with st.form("sweep_params"):
    st.subheader("Sweep")
    col1, col2 = st.columns(2)
    with col1:
        f1 = st.number_input("From (Hz)", min_value=1.0, max_value=100000.0, value=20.0, step=1.0)
    with col2:
        f2 = st.number_input("to (Hz)", min_value=1.0, max_value=100000.0, value=20000.0, step=1.0)

    duration = st.number_input("Duration (s)", min_value=0.1, max_value=600.0, value=15.0, step=0.5)
    amplitude = st.slider("Amplitude", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
    st.caption(
        "Amplitude sets the sweep's playback level only (e.g. to avoid clipping a speaker or "
        "mic preamp). The inverse filter is always generated at full digital scale, since it's "
        "a deconvolution kernel, not something you play back."
    )

    col3, col4, col5 = st.columns(3)
    with col3:
        fs = st.selectbox("Sample rate (Hz)", [44100, 48000, 96000, 192000], index=1)
    with col4:
        bit_depth_label = st.selectbox("Bit depth", list(BIT_DEPTH_SUBTYPES.keys()), index=1)
    with col5:
        channels = st.selectbox("Channels", [1, 2], index=0)

    st.subheader("Fade and silence")
    st.caption(
        "Fade-out avoids a click if the sweep doesn't end on a zero-crossing. "
        "Tail silence captures the full decay (e.g. room reverberation) before "
        "deconvolution — without it the impulse response gets truncated."
    )
    col6, col7 = st.columns(2)
    with col6:
        fade_out_ms = st.number_input("Fade-out (ms)", min_value=0.0, max_value=1000.0, value=10.0, step=1.0)
    with col7:
        tail_silence_s = st.number_input("Tail silence (s)", min_value=0.0, max_value=60.0, value=2.0, step=0.5)

    submitted = st.form_submit_button("Generate")

if submitted:
    if f2 <= f1:
        st.error("'to (Hz)' must be greater than 'From (Hz)'.")
    elif f2 > fs / 2:
        st.error(f"'to (Hz)' ({f2:g} Hz) exceeds the Nyquist frequency for the selected sample rate ({fs} Hz).")
    else:
        sweep = exponential_sweep(f1, f2, duration, fs, amplitude=amplitude, fade_out_ms=fade_out_ms)
        sweep = add_tail_silence(sweep, fs, tail_silence_s)

        inv = inverse_filter(f1, f2, duration, fs, fade_out_ms=fade_out_ms)

        if channels == 2:
            sweep = np.column_stack([sweep, sweep])
            inv = np.column_stack([inv, inv])

        subtype = BIT_DEPTH_SUBTYPES[bit_depth_label]
        tag = f"{int(f1)}-{int(f2)}Hz_{int(duration)}s_{fs}Hz_{subtype}"

        sweep_buf = io.BytesIO()
        sf.write(sweep_buf, sweep, fs, subtype=subtype, format="WAV")

        inv_buf = io.BytesIO()
        sf.write(inv_buf, inv, fs, subtype=subtype, format="WAV")

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f"ESGE_Sweep_{tag}.wav", sweep_buf.getvalue())
            zf.writestr(f"ESGE_InverseFilter_{tag}.wav", inv_buf.getvalue())

        # Stored in session_state because clicking the download_button below
        # triggers a script rerun, which would otherwise fall outside this
        # `if submitted:` block and make the button disappear.
        st.session_state["zip_bytes"] = zip_buf.getvalue()
        st.session_state["zip_name"] = f"ESGE_{tag}.zip"
        st.session_state["summary"] = (
            f"Generated {duration:g} s sweep ({f1:g}-{f2:g} Hz, {fs} Hz, {bit_depth_label}, "
            f"{'mono' if channels == 1 else 'stereo'}) with {tail_silence_s:g} s tail silence."
        )

if "zip_bytes" in st.session_state:
    st.success(st.session_state["summary"])
    st.download_button(
        "Download sweep + inverse filter (ZIP)",
        data=st.session_state["zip_bytes"],
        file_name=st.session_state["zip_name"],
        mime="application/zip",
    )
    st.info(
        "The ZIP contains the sweep WAV and the matched inverse filter WAV. To recover an "
        "impulse response: play the sweep through the system under test, record the response, "
        "then convolve the recording with the inverse filter. Normalise/calibrate against a "
        "known reference before drawing measurement conclusions."
    )
