
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ECG Signal Visualizer",
    layout="wide"
)

st.title("ECG Signal Visualizer")

st.markdown(
    "A biomedical signal processing application "
    "for ECG visualization, noise reduction, "
    "and heart rate estimation."
)

st.divider()

# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.header("Signal Configuration")

heart_rate = st.sidebar.slider(
    "Simulated Heart Rate (BPM)",
    min_value=50,
    max_value=120,
    value=72
)

noise_level = st.sidebar.slider(
    "Noise Intensity",
    min_value=0.0,
    max_value=0.5,
    value=0.25,
    step=0.05
)

# --------------------------------------------------
# ECG SIGNAL GENERATION
# --------------------------------------------------

sampling_rate = 500
duration = 10

time = np.arange(
    0, duration, 1 / sampling_rate
)

ecg = np.zeros(len(time))

beat_interval = 60 / heart_rate

for beat in np.arange(
    0.5, duration, beat_interval
):

    # P wave
    ecg += 0.15 * np.exp(
        -((time - (beat - 0.2)) / 0.04)**2
    )

    # Q wave
    ecg += -0.1 * np.exp(
        -((time - (beat - 0.04)) / 0.015)**2
    )

    # R wave
    ecg += 1.0 * np.exp(
        -((time - beat) / 0.012)**2
    )

    # S wave
    ecg += -0.25 * np.exp(
        -((time - (beat + 0.04)) / 0.02)**2
    )

    # T wave
    ecg += 0.3 * np.exp(
        -((time - (beat + 0.25)) / 0.07)**2
    )

# --------------------------------------------------
# NOISE GENERATION
# --------------------------------------------------

np.random.seed(42)

noise = noise_level * np.random.normal(
    0, 1, len(ecg)
)

noisy_ecg = ecg + noise

# --------------------------------------------------
# DIGITAL SIGNAL FILTERING
# --------------------------------------------------

cutoff_frequency = 40

b, a = butter(
    4,
    cutoff_frequency / (sampling_rate / 2),
    btype="low"
)

filtered_ecg = filtfilt(
    b, a, noisy_ecg
)

# --------------------------------------------------
# R-PEAK DETECTION
# --------------------------------------------------

peaks, _ = find_peaks(
    filtered_ecg,
    distance=int(0.45 * sampling_rate),
    prominence=0.5
)

if len(peaks) >= 2:

    rr_intervals = np.diff(time[peaks])

    estimated_hr = (
        60 / np.mean(rr_intervals)
    )

else:
    estimated_hr = 0

# --------------------------------------------------
# HEART RATE ANALYSIS
# --------------------------------------------------

st.subheader("Signal Analysis")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Estimated Heart Rate",
    f"{estimated_hr:.1f} BPM"
)

col2.metric(
    "Detected R-Peaks",
    len(peaks)
)

col3.metric(
    "Sampling Frequency",
    f"{sampling_rate} Hz"
)

st.divider()

# --------------------------------------------------
# FILTERED ECG VISUALIZATION
# --------------------------------------------------

st.subheader("Filtered ECG Signal")

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(
    time,
    filtered_ecg,
    linewidth=1,
    label="Filtered ECG"
)

ax.scatter(
    time[peaks],
    filtered_ecg[peaks],
    color="red",
    s=25,
    label="Detected R-Peaks",
    zorder=3
)

ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude (a.u.)")
ax.set_title("ECG Waveform and R-Peak Detection")

ax.legend()
ax.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)

# --------------------------------------------------
# SIGNAL COMPARISON
# --------------------------------------------------

st.subheader("Signal Processing Comparison")

fig2, ax2 = plt.subplots(figsize=(12, 4))

ax2.plot(
    time,
    noisy_ecg,
    alpha=0.4,
    linewidth=0.8,
    label="Noisy ECG"
)

ax2.plot(
    time,
    filtered_ecg,
    linewidth=1,
    label="Filtered ECG"
)

ax2.set_xlabel("Time (seconds)")
ax2.set_ylabel("Amplitude (a.u.)")
ax2.set_title("Noisy and Filtered ECG Comparison")

ax2.legend()
ax2.grid(alpha=0.3)

st.pyplot(fig2)
plt.close(fig2)

# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

with st.expander("About this application"):

    st.write(
        "This application demonstrates basic "
        "biomedical signal processing using "
        "simulated electrocardiogram data."
    )

    st.write(
        "Processing techniques include signal "
        "generation, artificial noise addition, "
        "Butterworth low-pass filtering, "
        "R-peak detection and heart rate estimation."
    )

    st.write(
        "This educational prototype is not "
        "intended for clinical diagnosis."
    )

st.caption(
    "ECG Signal Visualizer | "
    "Developed using Python, NumPy, SciPy, "
    "Matplotlib and Streamlit"
)
