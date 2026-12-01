
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import resample_poly
from math import gcd
from itertools import combinations


# ============================================================
# PATHS
# ============================================================

DATASET_PATH = Path(
    r"C:\Users\dutka\OneDrive\Documents\DU\Intelligent-ECG-Denoising\dataset"
)

NSRDB_PATH = DATASET_PATH / "NSRDB"
NSTDB_PATH = DATASET_PATH / "NSTDB"

OUTPUT_PATH = (
    DATASET_PATH
    / "python"
    / "noise_generation 30s"
    / "MIXED_NOISE"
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

PLI_FREQUENCY = 50


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("                  MIXED NOISE DATASET GENERATOR")
print("=" * 70)


# ============================================================
# RESAMPLING FUNCTION
# ============================================================

def resample_noise(noise, original_fs, target_fs):

    if original_fs == target_fs:
        return noise

    g = gcd(
        int(original_fs),
        int(target_fs)
    )

    up = int(target_fs // g)
    down = int(original_fs // g)

    return resample_poly(
        noise,
        up,
        down
    )


# ============================================================
# READ CLEAN ECG
# ============================================================

print("\nReading clean ECG...")

ecg_signal, ecg_fields = wfdb.rdsamp(
    str(NSRDB_PATH / ECG_RECORD)
)

ecg_fs = ecg_fields["fs"]

required_samples = int(DURATION * ecg_fs)

clean_ecg = ecg_signal[
    :required_samples,
    ECG_CHANNEL
]

if len(clean_ecg) != required_samples:
    raise ValueError("Insufficient ECG samples.")


# ============================================================
# READ NSTDB NOISE SOURCES
# ============================================================

print("Reading NSTDB noise sources...")

bw_signal, bw_fields = wfdb.rdsamp(
    str(NSTDB_PATH / "bw")
)

ma_signal, ma_fields = wfdb.rdsamp(
    str(NSTDB_PATH / "ma")
)

em_signal, em_fields = wfdb.rdsamp(
    str(NSTDB_PATH / "em")
)


# ============================================================
# EXTRACT NOISE SIGNALS
# ============================================================

bw = bw_signal[:, 0]
emg = em_signal[:, 0]
motion = ma_signal[:, 0]


# ============================================================
# SAMPLING-RATE INFORMATION
# ============================================================

print("\nSampling-rate information")
print("-" * 70)

print(f"ECG sampling rate       : {ecg_fs:g} Hz")
print(f"BW sampling rate        : {bw_fields['fs']:g} Hz")
print(f"EMG sampling rate       : {ma_fields['fs']:g} Hz")
print(f"Motion sampling rate    : {em_fields['fs']:g} Hz")
print(f"PLI frequency           : {PLI_FREQUENCY} Hz")


# ============================================================
# RESAMPLE NOISE TO ECG SAMPLING RATE
# ============================================================

bw = resample_noise(
    bw,
    bw_fields["fs"],
    ecg_fs
)

emg = resample_noise(
    emg,
    em_fields["fs"],
    ecg_fs
)

motion = resample_noise(
    motion,
    ma_fields["fs"],
    ecg_fs
)


# ============================================================
# DISPLAY RESAMPLING INFORMATION
# ============================================================

print("\nResampling noise signals to ECG sampling rate...")

print(f"BW samples after resampling     : {len(bw)}")
print(f"EMG samples after resampling    : {len(emg)}")
print(f"Motion samples after resampling : {len(motion)}")


# ============================================================
# MATCH SIGNAL LENGTHS
# ============================================================

if min(len(bw), len(emg), len(motion)) < required_samples:
    raise ValueError("One or more noise signals are too short.")

bw = bw[:required_samples]
emg = emg[:required_samples]
motion = motion[:required_samples]


# ============================================================
# GENERATE SYNTHETIC PLI
# ============================================================

time = np.arange(required_samples) / ecg_fs

pli = np.sin(
    2 * np.pi * PLI_FREQUENCY * time
)


# ============================================================
# STORE ALL NOISE SOURCES
# ============================================================

noise_sources = {
    "BW": bw,
    "PLI": pli,
    "EMG": emg,
    "MOTION": motion
}


# ============================================================
# GENERATE ALL COMBINATIONS
# ============================================================

noise_names = list(noise_sources.keys())

all_combinations = []

for r in range(2, len(noise_names) + 1):

    all_combinations.extend(
        combinations(noise_names, r)
    )


two_noise = [
    combo for combo in all_combinations
    if len(combo) == 2
]

three_noise = [
    combo for combo in all_combinations
    if len(combo) == 3
]

four_noise = [
    combo for combo in all_combinations
    if len(combo) == 4
]


# ============================================================
# DISPLAY NOISE COMBINATIONS
# ============================================================

print("\nNoise combinations")
print("-" * 70)

print("\n2-NOISE COMBINATIONS:")

for combo in two_noise:
    print("  " + " + ".join(combo))

print("\n3-NOISE COMBINATIONS:")

for combo in three_noise:
    print("  " + " + ".join(combo))

print("\n4-NOISE COMBINATION:")

for combo in four_noise:
    print("  " + " + ".join(combo))


# ============================================================
# DISPLAY TOTAL DATASET COUNT
# ============================================================

total_combinations = len(all_combinations)

total_datasets = (
    total_combinations * len(SNR_LEVELS)
)

print("\n" + "-" * 70)

print(f"Total combinations     : {total_combinations}")
print(f"SNR levels             : {len(SNR_LEVELS)}")
print(f"Total datasets         : {total_datasets}")


# ============================================================
# GENERATE MIXED-NOISE DATASETS
# ============================================================

print("\nGenerating mixed-noise ECG data...")
print("-" * 70)


ecg_power = np.mean(clean_ecg ** 2)

if ecg_power == 0:
    raise ValueError("Clean ECG has zero power.")


for combo in all_combinations:

    # --------------------------------------------------------
    # COMBINE SELECTED NOISE SOURCES
    # --------------------------------------------------------

    combined_noise = np.zeros(required_samples)

    for noise_name in combo:

        combined_noise += noise_sources[noise_name]

    combination_name = "_".join(combo)

    noise_power = np.mean(combined_noise ** 2)

    if noise_power == 0:
        raise ValueError(
            f"Zero noise power for {combination_name}"
        )


    # --------------------------------------------------------
    # GENERATE EACH SNR LEVEL
    # --------------------------------------------------------

    for snr_db in SNR_LEVELS:

        target_noise_power = (
            ecg_power / (10 ** (snr_db / 10))
        )

        scale = np.sqrt(
            target_noise_power / noise_power
        )

        scaled_noise = combined_noise * scale

        noisy_ecg = clean_ecg + scaled_noise


        # ----------------------------------------------------
        # ACTUAL SNR VERIFICATION
        # ----------------------------------------------------

        actual_snr = 10 * np.log10(
            ecg_power / np.mean(scaled_noise ** 2)
        )


        # ----------------------------------------------------
        # SAVE NUMERICAL DATA
        # ----------------------------------------------------

        data_file = (
            DATA_OUTPUT
            / f"16265_ECG1_MIXED_{combination_name}_{snr_db}dB.npz"
        )

        np.savez(
            data_file,

            time=time,

            clean_ecg=clean_ecg,

            mixed_noise=scaled_noise,

            noisy_ecg=noisy_ecg,

            sampling_rate=ecg_fs,

            snr_db=snr_db,

            actual_snr_db=actual_snr,

            record=ECG_RECORD,

            channel=ECG_CHANNEL,

            noise_class="MIXED",

            noise_count=len(combo),

            noise_types=",".join(combo)
        )


        # ----------------------------------------------------
        # SAVE GRAPH
        # ----------------------------------------------------

        graph_file = (
            GRAPH_OUTPUT
            / f"16265_ECG1_MIXED_{combination_name}_{snr_db}dB.png"
        )

        plt.figure(figsize=(14, 8))

        plt.subplot(3, 1, 1)

        plt.plot(time, clean_ecg)

        plt.title("Clean ECG — NSRDB 16265 ECG1")

        plt.ylabel("Amplitude")
        plt.grid(True, alpha=0.3)


        plt.subplot(3, 1, 2)

        plt.plot(time, scaled_noise)

        plt.title(
            f"Mixed Noise: {' + '.join(combo)}"
        )

        plt.ylabel("Amplitude")
        plt.grid(True, alpha=0.3)


        plt.subplot(3, 1, 3)

        plt.plot(time, noisy_ecg)

        plt.title(
            f"ECG + {' + '.join(combo)} — SNR {snr_db} dB"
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


        # ----------------------------------------------------
        # TERMINAL OUTPUT
        # ----------------------------------------------------

        print(
            f"{combination_name:<30} | "
            f"SNR {snr_db:>2} dB | "
            f"Actual {actual_snr:>5.2f} dB | Saved"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("                MIXED NOISE GENERATION COMPLETE")
print("=" * 70)

print(f"\nECG record          : {ECG_RECORD}")
print("ECG channel         : ECG1")
print(f"Sampling rate       : {ecg_fs:g} Hz")
print(f"Duration            : {DURATION} seconds")

print("\nCombination summary:")

print(f"  2-noise           : {len(two_noise)}")
print(f"  3-noise           : {len(three_noise)}")
print(f"  4-noise           : {len(four_noise)}")

print(f"\nTotal combinations  : {total_combinations}")
print(f"SNR levels          : {len(SNR_LEVELS)}")
print(f"Total datasets      : {total_datasets}")

print(f"\nData saved to       : {DATA_OUTPUT}")
print(f"Graphs saved to     : {GRAPH_OUTPUT}")

print("\n" + "=" * 70)
print("                       ALL DONE ✓")
print("=" * 70)
