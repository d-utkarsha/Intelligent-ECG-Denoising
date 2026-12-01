
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import resample_poly
from math import gcd


# ============================================================
# PATHS
# ============================================================

DATASET_PATH = Path(
    r"C:\Users\dutka\OneDrive\Documents\DU\Intelligent-ECG-Denoising\dataset"
)

NSRDB_PATH = DATASET_PATH / "NSRDB"
NSTDB_PATH = DATASET_PATH / "NSTDB"

MOTION_PATH = NSTDB_PATH / "ma"

OUTPUT_PATH = (
    DATASET_PATH
    / "python"
    / "noise_generation 30s"
    / "MOTION_ARTIFACT"
    / "output"
)

DATA_OUTPUT = OUTPUT_PATH / "data"
GRAPH_OUTPUT = OUTPUT_PATH / "graphs"

DATA_OUTPUT.mkdir(parents=True, exist_ok=True)
GRAPH_OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

ECG_RECORD = "16265"
ECG_CHANNEL = 0

DURATION = 30
SNR_LEVELS = [24, 18, 12, 6]


# ============================================================
# HEADER
# ============================================================

print("=" * 65)
print("          MOTION ARTIFACT DATASET GENERATOR")
print("=" * 65)


# ============================================================
# READ CLEAN ECG
# ============================================================

print("\nReading clean ECG...")

ecg_signal, ecg_fields = wfdb.rdsamp(
    str(NSRDB_PATH / ECG_RECORD)
)

ecg_fs = ecg_fields["fs"]

clean_ecg = ecg_signal[
    :int(DURATION * ecg_fs),
    ECG_CHANNEL
]


# ============================================================
# READ NSTDB MOTION ARTIFACT
# ============================================================

print("Reading NSTDB electrode-motion noise...")

motion_signal, motion_fields = wfdb.rdsamp(
    str(MOTION_PATH)
)

motion_fs = motion_fields["fs"]

motion = motion_signal[:, 0]


# ============================================================
# DISPLAY INFORMATION
# ============================================================

print()
print(f"ECG sampling rate       : {ecg_fs} Hz")
print(f"Motion sampling rate    : {motion_fs} Hz")
print(f"ECG duration used       : {DURATION} seconds")


# ============================================================
# RESAMPLE MOTION ARTIFACT
# ============================================================

if motion_fs != ecg_fs:

    print("Resampling motion artifact to ECG sampling rate...")

    g = gcd(int(motion_fs), int(ecg_fs))

    up = int(ecg_fs // g)
    down = int(motion_fs // g)

    motion = resample_poly(
        motion,
        up,
        down
    )

    print(
        f"Motion samples after resampling: {len(motion)}"
    )

else:

    print("Motion artifact already matches ECG sampling rate.")


# ============================================================
# MATCH LENGTH
# ============================================================

required_samples = len(clean_ecg)

if len(motion) < required_samples:
    raise ValueError(
        "Motion artifact signal is shorter than the selected ECG segment."
    )

motion = motion[:required_samples]


# ============================================================
# TIME AXIS
# ============================================================

time = np.arange(
    len(clean_ecg)
) / ecg_fs


# ============================================================
# GENERATE MOTION ARTIFACT DATA
# ============================================================

print("\nGenerating motion-artifact-contaminated ECG...")

for snr_db in SNR_LEVELS:

    # ECG signal power
    ecg_power = np.mean(clean_ecg ** 2)

    # Motion artifact power
    motion_power = np.mean(motion ** 2)

    if motion_power == 0:
        raise ValueError("Motion artifact has zero power.")

    # Required noise power
    target_noise_power = (
        ecg_power / (10 ** (snr_db / 10))
    )

    # Scaling factor
    scale = np.sqrt(
        target_noise_power / motion_power
    )

    # Scale motion artifact
    scaled_motion = motion * scale

    # Add motion artifact to ECG
    noisy_ecg = clean_ecg + scaled_motion

    # Calculate actual SNR
    actual_snr = 10 * np.log10(
        ecg_power / np.mean(scaled_motion ** 2)
    )


    # ========================================================
    # SAVE NUMERICAL DATA
    # ========================================================

    data_file = (
        DATA_OUTPUT
        / f"16265_ECG1_MOTION_{snr_db}dB.npz"
    )

    np.savez(
        data_file,
        time=time,
        clean_ecg=clean_ecg,
        motion_artifact=scaled_motion,
        noisy_ecg=noisy_ecg,
        sampling_rate=ecg_fs,
        original_motion_sampling_rate=motion_fs,
        snr_db=snr_db,
        actual_snr_db=actual_snr,
        record=ECG_RECORD,
        channel=ECG_CHANNEL,
        noise_class="MOTION_ARTIFACT"
    )


    # ========================================================
    # SAVE GRAPH
    # ========================================================

    graph_file = (
        GRAPH_OUTPUT
        / f"16265_ECG1_MOTION_{snr_db}dB.png"
    )

    plt.figure(figsize=(14, 8))

    plt.subplot(3, 1, 1)
    plt.plot(time, clean_ecg)
    plt.title("Clean ECG — NSRDB 16265 ECG1")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 2)
    plt.plot(time, scaled_motion)
    plt.title(
        f"Electrode-Motion Artifact — {snr_db} dB"
    )
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    plt.plot(time, noisy_ecg)
    plt.title(
        f"ECG + Motion Artifact — SNR {snr_db} dB"
    )
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        graph_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"SNR {snr_db:>2} dB  →  "
        f"Data: {data_file.name}  |  "
        f"Graph: {graph_file.name}  |  "
        f"Actual SNR: {actual_snr:.2f} dB"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("       MOTION ARTIFACT GENERATION COMPLETE")
print("=" * 65)

print(f"\nData saved to   : {DATA_OUTPUT}")
print(f"Graphs saved to : {GRAPH_OUTPUT}")

print("\n" + "=" * 65)
print("                    ALL DONE ✓")
print("=" * 65)
