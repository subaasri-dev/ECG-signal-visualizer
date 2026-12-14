
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="ECG Signal Visualizer",
    page_icon="",
    layout="wide"
)

st.title("ECG Signal Visualizer")
st.caption("Biomedical Signal Processing | ECG Analysis Platform")

st.markdown("""
An interactive application for ECG signal generation, visualization,
filtering and basic heart rate estimation.
""")

# ---------------- SIGNAL PROCESSING ----------------

def filter_ecg(signal, fs, cutoff=40):
    nyquist = fs / 2

    if cutoff >= nyquist or len(signal) < 30:
        return None

    b, a = butter(4, cutoff / nyquist, btype="low")
    return filtfilt(b, a, signal)


def detect_peaks(signal, fs):
    if len(signal) < fs:
        return np.array([])

    prominence = max(0.35 * np.std(signal), 0.01)

    peaks, _ = find_peaks(
        signal,
        distance=int(0.30 * fs),
        prominence=prominence
    )

    return peaks


def calculate_bpm(peaks, fs):
    if len(peaks) < 2:
        return None

    intervals = np.diff(peaks) / fs

    valid_intervals = intervals[
        (intervals >= 0.30) & (intervals <= 2.0)
    ]

    if len(valid_intervals) == 0:
        return None

    return 60 / np.mean(valid_intervals)


# ---------------- ECG SIMULATION ----------------

def generate_ecg(fs, duration, heart_rate, noise_level):

    t = np.arange(0, duration, 1 / fs)
    signal = np.zeros(len(t))

    beat_interval = 60 / heart_rate
    beat_times = np.arange(0.5, duration, beat_interval)

    for beat in beat_times:

        signal += 0.12 * np.exp(
            -((t - (beat - 0.20)) / 0.045) ** 2
        )

        signal += -0.15 * np.exp(
            -((t - (beat - 0.04)) / 0.012) ** 2
        )

        signal += 1.0 * np.exp(
            -((t - beat) / 0.015) ** 2
        )

        signal += -0.25 * np.exp(
            -((t - (beat + 0.035)) / 0.015) ** 2
        )

        signal += 0.30 * np.exp(
            -((t - (beat + 0.25)) / 0.07) ** 2
        )

    rng = np.random.default_rng(42)
    noise = rng.normal(0, noise_level, len(t))

    return t, signal + noise


# ---------------- SIDEBAR ----------------

st.sidebar.header("Analysis Settings")

mode = st.sidebar.selectbox(
    "Select ECG Mode",
    ["Simulation Mode", "Upload ECG Data"]
)

# ---------------- SIMULATION MODE ----------------

if mode == "Simulation Mode":

    st.subheader("ECG Signal Simulation")

    heart_rate = st.sidebar.slider(
        "Heart Rate (BPM)", 40, 150, 75
    )

    noise_level = st.sidebar.slider(
        "Noise Level", 0.0, 0.5, 0.05, 0.01
    )

    fs = 500
    duration = 10

    t, original_signal = generate_ecg(
        fs, duration, heart_rate, noise_level
    )

    signal = original_signal

# ---------------- UPLOAD MODE ----------------

else:

    st.subheader("Upload ECG Dataset")

    uploaded_file = st.file_uploader(
        "Upload ECG data in CSV format",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info("Upload a CSV file to begin ECG analysis.")
        st.stop()

    try:
        df = pd.read_csv(uploaded_file)

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if not numeric_columns:
            st.error("No numeric ECG signal columns found.")
            st.stop()

        signal_column = st.selectbox(
            "Select ECG Signal Column",
            numeric_columns
        )

        fs = st.sidebar.number_input(
            "Sampling Frequency (Hz)",
            min_value=50,
            max_value=5000,
            value=500,
            step=50
        )

        signal = df[signal_column].dropna().to_numpy(
            dtype=float
        )

        signal = signal[np.isfinite(signal)]

        if len(signal) < fs:
            st.error(
                "Please upload at least one second of valid ECG data."
            )
            st.stop()

        t = np.arange(len(signal)) / fs

        st.success("ECG dataset uploaded successfully.")

        st.write("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

    except Exception as e:
        st.error(f"Unable to read CSV file: {e}")
        st.stop()

# ---------------- SIGNAL ANALYSIS ----------------

filtered_signal = filter_ecg(signal, fs)

if filtered_signal is None:
    st.error(
        "Signal is too short or sampling frequency is insufficient "
        "for the selected filter."
    )
    st.stop()

peaks = detect_peaks(filtered_signal, fs)
bpm = calculate_bpm(peaks, fs)

# ---------------- RESULTS ----------------

st.divider()
st.subheader("ECG Analysis Results")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Estimated Heart Rate",
        f"{bpm:.1f} BPM" if bpm is not None else "Unavailable"
    )

with col2:
    st.metric(
        "Detected R-Peaks",
        len(peaks)
    )

with col3:
    st.metric(
        "Sampling Frequency",
        f"{fs} Hz"
    )

# ---------------- WAVEFORM ----------------

st.divider()
st.subheader("ECG Waveform Visualization")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(t, signal, linewidth=0.8, label="Original ECG")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("Original ECG Signal")
ax.grid(True, alpha=0.3)
ax.legend()

st.pyplot(fig)
plt.close(fig)

# ---------------- FILTERED SIGNAL ----------------

st.subheader("Filtered ECG Signal")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    t,
    filtered_signal,
    linewidth=0.9,
    label="Filtered ECG"
)

if len(peaks) > 0:
    ax.scatter(
        t[peaks],
        filtered_signal[peaks],
        color="red",
        s=20,
        label="Detected R-Peaks"
    )

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("Filtered ECG with R-Peak Detection")
ax.grid(True, alpha=0.3)
ax.legend()

st.pyplot(fig)
plt.close(fig)

# ---------------- SIGNAL COMPARISON ----------------

st.subheader("Original vs Filtered Signal")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    t, signal,
    alpha=0.6,
    linewidth=0.7,
    label="Original Signal"
)

ax.plot(
    t, filtered_signal,
    linewidth=1,
    label="Filtered Signal"
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude")
ax.set_title("Signal Processing Comparison")
ax.grid(True, alpha=0.3)
ax.legend()

st.pyplot(fig)
plt.close(fig)

# ---------------- EDUCATIONAL INFORMATION ----------------

st.divider()

with st.expander("About This Application"):

    st.write("""
    This application demonstrates fundamental ECG signal processing.

    **Implemented techniques:**

    - ECG signal simulation
    - CSV-based ECG data upload
    - Butterworth low-pass filtering
    - R-peak detection
    - Heart rate estimation
    - ECG waveform visualization

    The application is intended for educational and
    biomedical engineering demonstration purposes.
    It is not a medical diagnostic tool.
    """)

st.caption(
    "ECG Signal Visualizer | Biomedical Engineering Project"
    )
    
