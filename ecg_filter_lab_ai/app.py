"""
==============================================================================
ECG FILTER LAB AI — Interactive Streamlit Application with AI Classification
==============================================================================

Workflow:
1. Load signal (NPZ/CSV/WFDB) from sidebar
2. Click "Run Pipeline" to start AI detection + filtering
3. AI classifier automatically detects noise type(s) from the signal
4. AI routes signal through appropriate filter cascade:
     BW(HPF 0.5Hz) → PLI(Notch 50Hz) → EMG(Wavelet db6 L6) → MA(HPF 1.0Hz)
5. Analyze results — separate filtered output, time domain, frequency response,
   zoom, overlay, spectrogram, metrics, coefficients

Run: streamlit run app.py

Original ecg_filter_lab/ is preserved untouched. This is a new AI-integrated version.
"""

import streamlit as st
import sys
import time
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

# Add project root and AI+Filters src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

AI_FILTERS_SRC = PROJECT_ROOT / "AI+Filters" / "src"
if str(AI_FILTERS_SRC) not in sys.path:
    sys.path.insert(0, str(AI_FILTERS_SRC))

# Import local utils
from utils.io import (
    load_signal_file, list_available_signals, create_mixed_signal,
)
from utils.filters import (
    load_filter_coeffs, apply_single_filter, apply_filter_cascade,
    run_ai_classification, get_ai_filter_chain, get_filter_info,
    FILTER_DESCRIPTIONS, FILTER_DISPLAY_NAMES, NOISE_TO_FILTER_KEY,
)
from utils.plotting import (
    plot_time_comparison, plot_overlay_toggle, plot_frequency_response,
    plot_zoom, plot_spectrogram, plot_filter_coefficients,
)
from utils.metrics import compute_all_metrics, format_metrics_table
from ai_classifier import CLASS_FULL_NAMES

# Page config
st.set_page_config(
    page_title="ECG Filter Lab AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Default per-class AI detection thresholds (tunable via UI sliders)
DEFAULT_THRESHOLDS_UI = {
    'BW':  0.50,
    'EMG': 0.30,   # Lowered: EMG/MA are confounded, need more sensitivity
    'PLI': 0.50,
    'MA':  0.30,   # Lowered: EMG/MA are confounded, need more sensitivity
}

# Global window duration for scrolling
GLOBAL_WINDOW_DURATION = 3.0  # seconds


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def _init_state():
    defaults = {
        'signal_data': None,
        'filtered_signal': None,
        'ai_classification': None,
        'filter_chain': None,
        'filter_steps': None,
        'metrics': None,
        'selected_noise_type': None,
        'filter_coeffs': None,
        'processing_status': 'idle',  # idle / running / done / error
        'processing_message': '',
        'processing_progress': 0.0,
        'error_message': None,
        'error_traceback': None,
        'mixed_noise_config': None,
        'ai_thresholds': DEFAULT_THRESHOLDS_UI.copy(),  # per-class thresholds
        'pipeline_run': False,  # whether pipeline has been run on current signal
        'global_start_time': 0.0,  # global scrollbar slider value (seconds)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ============================================================================
# PIPELINE EXECUTION
# ============================================================================

def run_full_pipeline(signal_data: dict, fs: float):
    """
    Execute the full AI → filter pipeline with step-by-step progress.
    Updates session state at each step so the UI can show progress.
    """
    noisy_ecg = signal_data['noisy_ecg']
    clean_ecg = signal_data.get('clean_ecg')

    # ---- STEP 1: AI Classification ----
    st.session_state.processing_status = 'running'
    st.session_state.processing_message = 'Running AI noise classification...'
    st.session_state.processing_progress = 0.10

    try:
        thresholds = st.session_state.get('ai_thresholds', DEFAULT_THRESHOLDS_UI.copy())
        ai_result = run_ai_classification(noisy_ecg, fs=fs, thresholds=thresholds)
        st.session_state.ai_classification = ai_result
        detected_classes = ai_result['detected']
        st.session_state.processing_progress = 0.40
        st.session_state.processing_message = f"AI detected: {', '.join(detected_classes) if detected_classes else 'CLEAN'}"

        # ---- STEP 2: Determine Filter Chain ----
        filter_chain = get_ai_filter_chain(detected_classes)
        st.session_state.filter_chain = filter_chain
        st.session_state.processing_progress = 0.60
        st.session_state.processing_message = f"Filter chain: {' → '.join(filter_chain) if filter_chain else 'PASSTHROUGH'}"

        # ---- STEP 3: Apply Filters ----
        st.session_state.processing_message = 'Applying filter cascade...'
        if filter_chain:
            filtered, steps = apply_filter_cascade(noisy_ecg, filter_chain)
            st.session_state.filtered_signal = filtered
            st.session_state.filter_steps = steps

            # Load coefficients for first filter (for display)
            if filter_chain:
                first_coeffs = load_filter_coeffs(filter_chain[0], PROJECT_ROOT)
                st.session_state.filter_coeffs = first_coeffs
                st.session_state.selected_noise_type = filter_chain[0]
        else:
            # No noise detected — passthrough
            st.session_state.filtered_signal = noisy_ecg.copy()
            st.session_state.filter_steps = []
            st.session_state.selected_noise_type = None
            st.session_state.filter_coeffs = None

        st.session_state.processing_progress = 0.85

        # ---- STEP 4: Compute Metrics ----
        if clean_ecg is not None:
            st.session_state.processing_message = 'Computing quality metrics...'
            st.session_state.metrics = compute_all_metrics(
                clean_ecg, noisy_ecg, st.session_state.filtered_signal, fs
            )

        st.session_state.processing_progress = 1.0
        st.session_state.processing_status = 'done'
        st.session_state.processing_message = 'Pipeline complete!'
        st.session_state.pipeline_run = True

    except Exception as e:
        st.session_state.processing_status = 'error'
        st.session_state.error_message = str(e)
        st.session_state.processing_message = f'Error: {e}'
        import traceback
        st.session_state.error_traceback = traceback.format_exc()


# ============================================================================
# RIGHT-SIDE LOADING PANEL (shown only when pipeline is running)
# ============================================================================

def show_loading_panel():
    """Display loading panel when pipeline is running."""
    st.markdown("## ⏳ Processing Pipeline")
    st.markdown("")

    # Progress bar
    progress = st.progress(st.session_state.processing_progress)
    st.markdown(f"**Status:** {st.session_state.processing_message}")
    st.markdown(f"**Progress:** {int(st.session_state.processing_progress * 100)}%")

    st.markdown("---")
    st.markdown("### Pipeline Steps:")
    steps = [
        ("🤖 AI Classification", "Detecting noise types from signal..."),
        ("🔗 Filter Chain", "Determining optimal filter cascade..."),
        ("⚡ Apply Filters", "Running BW/PLI/EMG/MA filters..."),
        ("📊 Metrics", "Computing SNR, correlation, PRD..."),
    ]
    for step_name, step_desc in steps:
        st.markdown(f"• **{step_name}** — {step_desc}")

    st.markdown("---")
    st.markdown("*Please wait while the AI classifier processes your ECG signal.*")
    st.markdown("*Model inference may take a few seconds.*")


# ============================================================================
# GLOBAL TIME-WINDOW SLIDER (in sidebar, always visible)
# ============================================================================

def get_global_time_window(time_arr, fs):
    """
    Returns (start_time, end_time, sliced_indices) based on global slider.
    The slider lives in the sidebar and syncs across all tabs.
    """
    total_duration = len(time_arr) / fs
    window_duration = GLOBAL_WINDOW_DURATION
    max_start = max(0.0, total_duration - window_duration)

    # Slider in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Global Time Window")
    st.sidebar.caption(f"Total signal duration: {total_duration:.1f}s")
    st.sidebar.caption(f"Window duration: {window_duration}s")

    def _on_window_slider_change():
        st.session_state.global_start_time = st.session_state.global_time_slider

    start_time = st.sidebar.slider(
        "Start Time (s)",
        min_value=0.0,
        max_value=max_start if max_start > 0 else total_duration,
        value=st.session_state.global_start_time,
        step=0.1,
        key="global_time_slider",
        on_change=_on_window_slider_change,
        help="Scroll through the entire signal. Applies to all time-domain graphs.",
    )

    # Update session state (covers initial load and direct assignment)
    st.session_state.global_start_time = start_time

    # Calculate slice indices
    start_idx = int(start_time * fs)
    end_time = min(start_time + window_duration, total_duration)
    end_idx = int(end_time * fs)
    end_idx = max(end_idx, start_idx + 1)
    end_idx = min(end_idx, len(time_arr))

    return start_idx, end_idx, start_time, end_time


# ============================================================================
# SIDEBAR — FILE LOADING ONLY
# ============================================================================

with st.sidebar:
    st.title("🫀 ECG Filter Lab AI")
    st.markdown("---")

    # --- Processing Status (sidebar shows brief status) ---
    if st.session_state.processing_status == 'running':
        st.info(f"⏳ {st.session_state.processing_message}")
        st.progress(st.session_state.processing_progress)
    elif st.session_state.processing_status == 'done':
        st.success(f"✅ {st.session_state.processing_message}")
        st.progress(1.0)
    elif st.session_state.processing_status == 'error':
        st.error(f"❌ {st.session_state.processing_message}")
        if st.session_state.get('error_traceback'):
            with st.expander("Error Details"):
                st.code(st.session_state.error_traceback)

    st.markdown("---")

    # --- File Loading Section ---
    st.subheader("📁 Load Signal")

    load_method = st.radio(
        "Input method",
        ["Browse Project Data", "Upload File"],
        horizontal=True,
    )

    if load_method == "Browse Project Data":
        available_files = list_available_signals(PROJECT_ROOT)

        if available_files:
            # Build noise type -> SNR mapping (main 4 noise types)
            main_noise_types = ['BASELINE_WANDER', 'PLI', 'EMG', 'MOTION_ARTIFACT']
            noise_snr_map = {nt: set() for nt in main_noise_types}

            for f in available_files:
                noise = f.get('noise_class', 'UNKNOWN')
                if noise == 'BW':
                    noise = 'BASELINE_WANDER'
                elif noise == 'MA':
                    noise = 'MOTION_ARTIFACT'
                snr = f.get('snr_db')
                if noise in noise_snr_map and snr is not None:
                    noise_snr_map[noise].add(snr)

            noise_types = [nt for nt in main_noise_types if noise_snr_map[nt]]
            noise_display = {
                'BASELINE_WANDER': 'BW — Baseline Wander',
                'PLI': 'PLI — Power Line Interference',
                'EMG': 'EMG — Electromyographic',
                'MOTION_ARTIFACT': 'MA — Motion Artifact',
            }

            # Mode tabs
            mode_tab = st.radio(
                "Signal Type",
                ["Single Noise", "Mixed Noise (Custom)", "AI Auto-Detect"],
                horizontal=True,
                help="Single: one noise type. Mixed: combine multiple. AI Auto-Detect: let classifier choose the file.",
            )

            if mode_tab == "Single Noise":
                selected_noise = st.selectbox(
                    "Noise Type",
                    options=noise_types,
                    format_func=lambda x: noise_display.get(x, x),
                    index=0,
                    key="single_noise_type",
                )
                available_snrs = sorted(noise_snr_map.get(selected_noise, []), reverse=True)
                selected_snr = st.selectbox(
                    "SNR (dB)",
                    options=available_snrs,
                    index=0,
                    key="single_snr",
                )
                matching_files = [
                    f for f in available_files
                    if f.get('noise_class') == selected_noise and f.get('snr_db') == selected_snr
                ]
                if matching_files:
                    file_info = matching_files[0]
                    st.caption(
                        f"📄 {file_info['name']} — {file_info['n_samples']} samples, "
                        f"{file_info['duration']:.1f}s @ {file_info['sampling_rate']}Hz"
                    )
                    if st.button("Load Signal", type="primary", width='stretch'):
                        # Reset state
                        for k in ['signal_data', 'filtered_signal', 'ai_classification',
                                  'filter_chain', 'filter_steps', 'metrics',
                                  'selected_noise_type', 'filter_coeffs',
                                  'processing_step', 'processing_status',
                                  'processing_message', 'processing_progress',
                                  'error_message', 'error_traceback',
                                  'mixed_noise_config', 'pipeline_run']:
                            st.session_state[k] = None if k != 'processing_status' else 'idle'
                        st.session_state.processing_progress = 0.0

                        with st.spinner("Loading signal..."):
                            st.session_state.signal_data = load_signal_file(file_info['path'])
                            st.session_state.mixed_noise_config = None
                        st.rerun()

            elif mode_tab == "Mixed Noise (Custom)":
                st.markdown("**Build mixed noise signal:**")
                num_components = st.number_input(
                    "Number of noise components", 1, 4, 2, key="mix_num"
                )
                mixed_config = []
                for i in range(num_components):
                    col1, col2 = st.columns(2)
                    with col1:
                        comp_noise = st.selectbox(
                            f"Component {i+1} Noise",
                            options=noise_types,
                            format_func=lambda x: noise_display.get(x, x),
                            index=min(i, len(noise_types) - 1),
                            key=f"mix_noise_{i}",
                        )
                    with col2:
                        comp_snrs = sorted(noise_snr_map.get(comp_noise, []), reverse=True)
                        comp_snr = st.selectbox(
                            f"Component {i+1} SNR",
                            options=comp_snrs,
                            index=0,
                            key=f"mix_snr_{i}",
                        )
                    mixed_config.append({'noise': comp_noise, 'snr': comp_snr})
                st.caption(
                    " → ".join(
                        [f"{noise_display[c['noise']].split(' — ')[0]} @ {c['snr']}dB"
                         for c in mixed_config]
                    )
                )
                if st.button("Load Mixed Signal", type="primary", width='stretch'):
                    for k in ['signal_data', 'filtered_signal', 'ai_classification',
                              'filter_chain', 'filter_steps', 'metrics',
                              'selected_noise_type', 'filter_coeffs',
                              'processing_step', 'processing_status',
                              'processing_message', 'processing_progress',
                              'error_message', 'error_traceback',
                              'mixed_noise_config', 'pipeline_run']:
                        st.session_state[k] = None if k != 'processing_status' else 'idle'
                    st.session_state.processing_progress = 0.0

                    progress_bar = st.progress(0, text="Loading components...")
                    status_text = st.empty()
                    mixed_signal = create_mixed_signal(mixed_config, available_files, PROJECT_ROOT)

                    for i, comp in enumerate(mixed_config):
                        progress = (i + 1) / len(mixed_config)
                        progress_bar.progress(progress, text=f"Processing {comp['noise']} @ {comp['snr']}dB ({i+1}/{len(mixed_config)})")
                        status_text.text(f"Loaded {comp['noise']} component...")

                    progress_bar.progress(1.0, text="Mixing complete!")
                    status_text.text("Mixed signal ready")

                    if mixed_signal is not None:
                        st.session_state.signal_data = mixed_signal
                        st.session_state.mixed_noise_config = mixed_config
                        st.rerun()
                    else:
                        st.error("Failed to create mixed signal. Check component availability.")

            else:  # AI Auto-Detect mode
                st.markdown("**AI Auto-Detect: Let classifier choose the signal**")
                if available_files:
                    # Build display labels with noise type, SNR, duration for ALL files
                    ai_file_options = []
                    ai_file_map = {}
                    for f in available_files:
                        noise = f.get('noise_class', 'UNKNOWN')
                        snr = f.get('snr_db', 'N/A')
                        snr_str = f"{snr} dB" if snr is not None else "N/A"
                        dur = f.get('duration', 0)
                        label = f"{f['name']} | {noise} | SNR: {snr_str} | {dur:.1f}s"
                        ai_file_options.append(label)
                        ai_file_map[label] = f

                    selected_ai_label = st.selectbox(
                        "Select file for AI analysis",
                        options=ai_file_options,
                        index=0,
                        key="ai_file_select",
                        help="Choose any available file. AI will detect the noise type automatically.",
                    )

                    ai_file_info = ai_file_map[selected_ai_label]
                    st.caption(
                        f"📄 {ai_file_info['name']} — {ai_file_info['noise_class']} | "
                        f"SNR: {ai_file_info['snr_db']} dB | {ai_file_info['duration']:.1f}s "
                        f"@ {ai_file_info['sampling_rate']}Hz"
                    )
                    if st.button("Load & Run AI Detection", type="primary", width='stretch'):
                        for k in ['signal_data', 'filtered_signal', 'ai_classification',
                                  'filter_chain', 'filter_steps', 'metrics',
                                  'selected_noise_type', 'filter_coeffs',
                                  'processing_step', 'processing_status',
                                  'processing_message', 'processing_progress',
                                  'error_message', 'error_traceback',
                                  'mixed_noise_config', 'pipeline_run']:
                            st.session_state[k] = None if k != 'processing_status' else 'idle'
                        st.session_state.processing_progress = 0.0

                        with st.spinner("Loading signal..."):
                            st.session_state.signal_data = load_signal_file(ai_file_info['path'])
                            st.session_state.mixed_noise_config = None
                        st.rerun()
                else:
                    st.warning("No signal files found in project data directories.")
        else:
            st.warning("No signal files found in project data directories.")

    else:  # Upload File
        uploaded = st.file_uploader(
            "Upload signal file",
            type=["npz", "csv", "dat", "hea"],
            accept_multiple_files=True,
            help="NPZ (project format), CSV (time,ecg), or WFDB (.dat+.hea — upload both files together)",
        )

        if uploaded and st.session_state.signal_data is None:
            import tempfile

            # Separate WFDB pair
            dat_file = None
            hea_file = None
            single_file = None

            for f in uploaded:
                if f.name.lower().endswith('.dat'):
                    dat_file = f
                elif f.name.lower().endswith('.hea'):
                    hea_file = f
                else:
                    single_file = f

            # Show file info like browse section does
            if dat_file is not None and hea_file is not None:
                st.caption(
                    f"📄 {dat_file.name} + {hea_file.name} (WFDB pair)"
                )
                if st.button("Load Signal", type="primary", width='stretch'):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        dat_path = Path(tmpdir) / dat_file.name
                        hea_path = Path(tmpdir) / hea_file.name
                        dat_path.write_bytes(dat_file.getvalue())
                        hea_path.write_bytes(hea_file.getvalue())
                        for k in ['signal_data', 'filtered_signal', 'ai_classification',
                                  'filter_chain', 'filter_steps', 'metrics',
                                  'selected_noise_type', 'filter_coeffs',
                                  'processing_step', 'processing_status',
                                  'processing_message', 'processing_progress',
                                  'error_message', 'error_traceback',
                                  'mixed_noise_config', 'pipeline_run']:
                            st.session_state[k] = None if k != 'processing_status' else 'idle'
                        st.session_state.processing_progress = 0.0

                        with st.spinner("Loading WFDB signal..."):
                            st.session_state.signal_data = load_signal_file(str(dat_path))
                            st.session_state.mixed_noise_config = None
                        st.rerun()

            elif dat_file is not None and hea_file is None:
                st.error(
                    "WFDB requires both .dat and .hea files. "
                    "Please upload both files together."
                )
            elif single_file is not None:
                st.caption(f"📄 {single_file.name}")
                if st.button("Load Signal", type="primary", width='stretch'):
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(single_file.name).suffix
                    ) as tmp:
                        tmp.write(single_file.getvalue())
                        tmp_path = tmp.name
                    for k in ['signal_data', 'filtered_signal', 'ai_classification',
                              'filter_chain', 'filter_steps', 'metrics',
                              'selected_noise_type', 'filter_coeffs',
                              'processing_step', 'processing_status',
                              'processing_message', 'processing_progress',
                              'error_message', 'error_traceback',
                              'mixed_noise_config', 'pipeline_run']:
                        st.session_state[k] = None if k != 'processing_status' else 'idle'
                    st.session_state.processing_progress = 0.0

                    with st.spinner("Loading uploaded file..."):
                        st.session_state.signal_data = load_signal_file(tmp_path)
                        st.session_state.mixed_noise_config = None
                    st.rerun()

    st.markdown("---")

    # --- Global Time Window Slider ---
    if st.session_state.signal_data is not None:
        data = st.session_state.signal_data
        noisy_ecg = data['noisy_ecg']
        fs = data.get('sampling_rate', 128.0)
        time_arr = data.get('time')
        if time_arr is None:
            time_arr = np.arange(len(noisy_ecg)) / fs
        get_global_time_window(time_arr, fs)

    st.markdown("---")

    # --- Manual Controls ---
    if st.session_state.signal_data is not None:
        st.subheader("⚙️ Controls")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            run_disabled = st.session_state.processing_status == 'running'
            if st.button("▶️ Run Pipeline", type="primary", width='stretch', disabled=run_disabled):
                sd = st.session_state.signal_data
                run_full_pipeline(sd, sd.get('sampling_rate', 128.0))
                st.rerun()
        with col_c2:
            if st.button("🗑️ Clear Signal", width='stretch'):
                for k in ['signal_data', 'filtered_signal', 'ai_classification',
                          'filter_chain', 'filter_steps', 'metrics',
                          'selected_noise_type', 'filter_coeffs',
                          'processing_step', 'processing_status',
                          'processing_message', 'processing_progress',
                          'error_message', 'error_traceback', 'mixed_noise_config',
                          'pipeline_run']:
                    st.session_state[k] = None if k != 'processing_status' else 'idle'
                st.session_state.processing_progress = 0.0
                st.rerun()

    st.markdown("---")
    st.caption("ECG Filter Lab AI — Intelligent ECG Denoising Project")


# ============================================================================
# MAIN CONTENT AREA
# ============================================================================

st.title("ECG Filter Lab AI — Signal Analysis & Filtering")

# --- RIGHT-SIDE LOADING PANEL (overrides everything when running) ---
if st.session_state.processing_status == 'running':
    show_loading_panel()
    st.stop()  # Stop here — only loading panel visible

if st.session_state.signal_data is None:
    # Welcome / empty state
    st.markdown("""
    ### Welcome to ECG Filter Lab AI

    **Workflow:**
    1. **Load a signal** from the sidebar (browse project data or upload)
    2. **Click "Run Pipeline"** to start AI detection + filtering
    3. **AI classifier automatically detects** noise type(s) from the signal
    4. **AI routes signal** through the appropriate filter cascade:
       - BW → HPF 0.5 Hz
       - PLI → Notch 50 Hz (Q=35)
       - EMG → db6 Wavelet L6 + Universal Threshold
       - MA → HPF 1.0 Hz
    5. **Analyze results** — separate filtered output, time domain, frequency response,
       zoom, metrics, coefficients

    **Supported formats:**
    - **NPZ** (project format): `noisy_ecg`, `clean_ecg`, `time`, `sampling_rate`, `noise_class`, `snr_db`
    - **CSV**: columns `time`, `ecg` (or `ecg1_mV`)
    - **WFDB**: `.dat` + `.hea` pairs

    **AI Detection:** The 1D-CNN classifier outputs 4 independent probabilities
    (BW, EMG, PLI, MA). Multiple classes can fire simultaneously for mixed noise.

    ---
    *Select a signal from the sidebar to begin.*
    """)

    with st.expander("📊 Available Project Data"):
        available_files = list_available_signals(PROJECT_ROOT)
        if available_files:
            import pandas as pd
            df = pd.DataFrame([{
                'File': f['name'],
                'Noise Type': f.get('noise_class', 'N/A'),
                'SNR (dB)': f.get('snr_db', 'N/A'),
                'Samples': f.get('n_samples', 'N/A'),
                'Duration (s)': f.get('duration', 'N/A'),
                'Location': f['folder'],
            } for f in available_files])
            st.dataframe(df, width='stretch', hide_index=True)
        else:
            st.write("No data files found.")

else:
    # Signal loaded — display signal info and processing results
    data = st.session_state.signal_data
    noisy_ecg = data['noisy_ecg']
    clean_ecg = data.get('clean_ecg')
    time_arr = data.get('time')
    fs = data.get('sampling_rate', 128.0)
    noise_class = data.get('noise_class', 'UNKNOWN')
    snr_db = data.get('snr_db', 'N/A')

    # Generate time array if not present
    if time_arr is None:
        time_arr = np.arange(len(noisy_ecg)) / fs

    # Get global time window values from sidebar slider (stored in session state)
    start_time = st.session_state.get('global_start_time', 0.0)
    end_time = min(start_time + GLOBAL_WINDOW_DURATION, len(time_arr) / fs)
    start_idx = int(start_time * fs)
    end_idx = int(end_time * fs)
    end_idx = max(end_idx, start_idx + 1)
    end_idx = min(end_idx, len(time_arr))

    # Slice all signals to the selected window
    time_win = time_arr[start_idx:end_idx]
    noisy_win = noisy_ecg[start_idx:end_idx]
    filtered_win = st.session_state.filtered_signal[start_idx:end_idx] if st.session_state.filtered_signal is not None else None
    clean_win = clean_ecg[start_idx:end_idx] if clean_ecg is not None else None

    # Header info bar
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("True Noise Type", noise_class)
    col2.metric("SNR (dB)", snr_db)
    col3.metric("Sampling Rate", f"{fs} Hz")
    col4.metric("Samples", len(noisy_ecg))
    col5.metric("Duration", f"{len(noisy_ecg) / fs:.1f} s")

    st.markdown("---")
    st.markdown(f"**📊 Viewing window:** {start_time:.1f}s → {end_time:.1f}s (3-second window)")

    # --- Run Pipeline Button (prominent, in main area) ---
    run_col1, run_col2 = st.columns([3, 1])
    with run_col1:
        if st.session_state.pipeline_run:
            st.success("✅ Pipeline has been run. Results displayed below.")
        else:
            st.info("👆 Click **▶️ Run Pipeline** in the sidebar to start AI detection + filtering.")
    with run_col2:
        if st.session_state.processing_status != 'running':
            if st.button("▶️ Run Pipeline Here", type="primary", width='stretch'):
                sd = st.session_state.signal_data
                run_full_pipeline(sd, sd.get('sampling_rate', 128.0))
                st.rerun()

    st.markdown("---")

    # ========================================================================
    # 1. AI NOISE CLASSIFICATION RESULTS (top)
    # ========================================================================
    st.subheader("🤖 AI Noise Classification Results")

    # Threshold selector row (under detected values)
    st.markdown("**Detection Thresholds**")
    thr_cols = st.columns(4)
    new_thresholds = {}
    for i, (cls, default_val) in enumerate(DEFAULT_THRESHOLDS_UI.items()):
        with thr_cols[i]:
            new_thresholds[cls] = st.slider(
                f"{cls}",
                min_value=0.0,
                max_value=1.0,
                value=float(st.session_state.ai_thresholds.get(cls, default_val)),
                step=0.05,
                key=f'thresh_{cls}',
                help=f"Threshold for {CLASS_FULL_NAMES.get(cls, cls)} detection",
            )

    # Check if thresholds changed — if so, offer to re-run
    if new_thresholds != st.session_state.ai_thresholds:
        st.session_state.ai_thresholds = new_thresholds
        st.warning("⚠️ Thresholds changed. Click **▶️ Run Pipeline** to re-run with new thresholds.")

    ai = st.session_state.ai_classification

    if ai is not None:
        probs = ai['probabilities']
        detected = ai['detected']

        # Show probabilities as metrics
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        col_p1.metric("BW", f"{probs.get('BW', 0):.3f}",
                      delta="Detected" if 'BW' in detected else None)
        col_p2.metric("EMG", f"{probs.get('EMG', 0):.3f}",
                      delta="Detected" if 'EMG' in detected else None)
        col_p3.metric("PLI", f"{probs.get('PLI', 0):.3f}",
                      delta="Detected" if 'PLI' in detected else None)
        col_p4.metric("MA", f"{probs.get('MA', 0):.3f}",
                      delta="Detected" if 'MA' in detected else None)

        st.info(f"**Detected Noise Classes:** {', '.join(detected) if detected else 'CLEAN (no noise)'}")

        # Show filter chain
        chain = st.session_state.filter_chain or []
        chain_str = " → ".join(
            [FILTER_DISPLAY_NAMES.get(f, f) for f in chain]
        ) if chain else "PASSTHROUGH (Clean)"
        st.success(f"**AI Filter Cascade:** {chain_str}")
    else:
        st.warning("AI classification has not been run yet. Click **▶️ Run Pipeline** in the sidebar.")

    st.markdown("---")

    # ========================================================================
    # 2. TABS (Time Domain, Metrics, Frequency Response, Zoom, Overlay, Spectrogram, Filter Coefficients)
    # ========================================================================
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📈 Time Domain",
        "📋 Metrics",
        "📊 Frequency Response",
        "🔍 Zoom (QRS)",
        "🔀 Overlay Toggle",
        "📈 Spectrogram",
        "🔧 Filter Coefficients",
    ])

    filtered = st.session_state.filtered_signal

    # --- TAB 1: Time Domain ---
    with tab1:
        st.subheader("Time Domain Comparison")
        view_mode = st.radio(
            "View Mode", ["Separate Panels", "Overlay Toggle"],
            horizontal=True, key="tab1_view"
        )
        if filtered_win is not None:
            if view_mode == "Separate Panels":
                fig = plot_time_comparison(
                    time_win, clean_win, noisy_win, filtered_win, noise_class, snr_db
                )
            else:
                fig = plot_overlay_toggle(
                    time_win, clean_win, noisy_win, filtered_win, noise_class, snr_db
                )
            st.plotly_chart(fig, width='stretch')
        else:
            fig = plot_time_comparison(
                time_win, clean_win, noisy_win, None, noise_class, snr_db
            )
            st.plotly_chart(fig, width='stretch')
            st.info("No filtered signal available. Run the pipeline from the sidebar.")

    # --- TAB 2: Metrics ---
    with tab2:
        st.subheader("Quality Metrics")
        metrics = st.session_state.metrics
        if metrics:
            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("SNR In", f"{metrics['snr_in_db']:.2f} dB")
            col_m2.metric("SNR Out", f"{metrics['snr_out_db']:.2f} dB")
            col_m3.metric("Improvement", f"{metrics['snr_improvement_db']:+.2f} dB")
            col_m4, col_m5, col_m6 = st.columns(3)
            col_m4.metric("MSE", f"{metrics['mse']:.6f}")
            col_m5.metric("Correlation", f"{metrics['correlation']:.6f}")
            col_m6.metric("PRD", f"{metrics['prd']:.2f}%")
            st.markdown("---")
            st.text(format_metrics_table(metrics))
        else:
            st.info("No clean reference available for metrics, or pipeline not run yet.")

    # --- TAB 3: Frequency Response ---
    with tab3:
        st.subheader("Frequency Response Analysis")
        chain = st.session_state.filter_chain or []
        if filtered is not None:
            fig = plot_frequency_response(
                noisy_ecg, filtered, fs, chain, noise_class
            )
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No filtered signal available. Run the pipeline from the sidebar.")

    # --- TAB 4: Zoom (QRS) ---
    with tab4:
        st.subheader("QRS Morphology Zoom")
        zoom_start = st.number_input("Start (s)", 0.0, 10.0, 2.0, 0.5, key="zoom_start")
        zoom_end = st.number_input("End (s)", 0.0, 10.0, 5.0, 0.5, key="zoom_end")
        if filtered_win is not None:
            fig = plot_zoom(
                time_win, clean_win, noisy_win, filtered_win,
                noise_class, snr_db, zoom_start, zoom_end
            )
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No filtered signal available. Run the pipeline from the sidebar.")

    # --- TAB 5: Overlay Toggle ---
    with tab5:
        st.subheader("Overlay Toggle — Noisy vs Filtered")
        if filtered_win is not None:
            fig = plot_overlay_toggle(
                time_win, clean_win, noisy_win, filtered_win, noise_class, snr_db
            )
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No filtered signal available. Run the pipeline from the sidebar.")

    # --- TAB 6: Spectrogram ---
    with tab6:
        st.subheader("Spectrogram — Time-Frequency Analysis")
        if filtered is not None:
            fig = plot_spectrogram(noisy_ecg, filtered, fs, noise_class)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No filtered signal available. Run the pipeline from the sidebar.")

    # --- TAB 7: Filter Coefficients ---
    with tab7:
        st.subheader("Filter Coefficients")
        chain = st.session_state.filter_chain or []
        if chain and st.session_state.filter_coeffs is not None:
            selected_filter = st.selectbox(
                "Select filter to view coefficients",
                options=chain,
                format_func=lambda k: FILTER_DISPLAY_NAMES.get(k, k),
                key="tab7_filter_select",
            )
            coeffs = load_filter_coeffs(selected_filter, PROJECT_ROOT)
            if coeffs is not None:
                fig = plot_filter_coefficients(coeffs, selected_filter)
                st.plotly_chart(fig, width='stretch')
            else:
                st.warning(f"Could not load coefficients for {selected_filter}")
        else:
            st.info("No filter cascade applied yet. Run the pipeline from the sidebar.")

    st.markdown("---")

    # ========================================================================
    # 3. FILTERED OUTPUT COMPARISON (bottom)
    # ========================================================================
    st.subheader("📊 Filtered Output Comparison")

    if st.session_state.filtered_signal is not None:
        filtered = st.session_state.filtered_signal
        chain = st.session_state.filter_chain or []
        chain_str = " → ".join(
            [FILTER_DISPLAY_NAMES.get(f, f) for f in chain]
        ) if chain else "PASSTHROUGH (Clean)"

        # Show filtered output info
        col_f1, col_f2, col_f3 = st.columns(3)
        col_f1.metric("Filtered Samples", len(filtered))
        col_f2.metric("Filter Chain", chain_str if len(chain_str) < 30 else chain_str[:27] + "...")
        col_f3.metric("Status", "✅ Filtered" if chain else "➖ Passthrough")

        # Filtered output waveform (separate, clean display) — using windowed data
        fig_filtered = go.Figure()
        fig_filtered.add_trace(go.Scatter(
            x=time_win, y=filtered_win,
            mode='lines', name='Filtered ECG',
            line=dict(color='#1f77b4', width=1.5)
        ))
        if clean_win is not None:
            fig_filtered.add_trace(go.Scatter(
                x=time_win, y=clean_win,
                mode='lines', name='Clean Reference',
                line=dict(color='#2ca02c', width=1), opacity=0.6
            ))
        fig_filtered.update_layout(
            title=f"Filtered ECG Output — Chain: {chain_str} ({start_time:.1f}s–{end_time:.1f}s)",
            xaxis_title="Time (s)", yaxis_title="Amplitude (mV)",
            height=350, template="plotly_white",
            showlegend=True, legend=dict(x=0.02, y=0.98),
            margin=dict(l=50, r=50, t=50, b=50)
        )
        st.plotly_chart(fig_filtered, width='stretch')

        # Noisy vs Filtered overlay — using windowed data
        fig_overlay = go.Figure()
        fig_overlay.add_trace(go.Scatter(
            x=time_win, y=noisy_win,
            mode='lines', name='Noisy Input',
            line=dict(color='#d62728', width=1), opacity=0.7
        ))
        fig_overlay.add_trace(go.Scatter(
            x=time_win, y=filtered_win,
            mode='lines', name='Filtered Output',
            line=dict(color='#1f77b4', width=1.5), opacity=0.8
        ))
        fig_overlay.update_layout(
            title=f"Noisy vs Filtered — Overlay Comparison ({start_time:.1f}s–{end_time:.1f}s)",
            xaxis_title="Time (s)", yaxis_title="Amplitude (mV)",
            height=350, template="plotly_white",
            showlegend=True, legend=dict(x=0.02, y=0.98),
            margin=dict(l=50, r=50, t=50, b=50)
        )
        st.plotly_chart(fig_overlay, width='stretch')
    else:
        st.info("No filtered output yet. Click **▶️ Run Pipeline** in the sidebar to start.")