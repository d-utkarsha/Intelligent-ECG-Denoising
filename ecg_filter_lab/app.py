#!/usr/bin/env python3
"""
====================================================================
ECG FILTER LAB — Interactive Streamlit Application
====================================================================

Workflow:
1. Load signal (NPZ/CSV/WFDB) — auto-detects noise type from metadata
2. Select/confirm noise type → loads pre-designed filter coefficients
3. Apply filter → view filtered output + measurements
4. Compare: time domain, frequency response, zoom, metrics table

Run: streamlit run app.py
"""

import streamlit as st
import sys
import numpy as np
from pathlib import Path

# Add project root to path for importing filter modules
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Page config
st.set_page_config(
    page_title="ECG Filter Lab",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import local modules
from utils.io import load_signal_file, list_available_signals, create_mixed_signal
from utils.filters import load_filter_coeffs, apply_sos_filter, apply_filter, get_filter_info
from utils.plotting import (
    plot_time_comparison,
    plot_frequency_response,
    plot_zoom,
    plot_zoom_with_markers,
    plot_overlay_toggle,
    plot_signal_psd,
    plot_spectrogram
)
from utils.metrics import compute_all_metrics, format_metrics_table

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

if 'signal_data' not in st.session_state:
    st.session_state.signal_data = None
if 'filtered_signal' not in st.session_state:
    st.session_state.filtered_signal = None
if 'selected_noise_type' not in st.session_state:
    st.session_state.selected_noise_type = None
if 'filter_coeffs' not in st.session_state:
    st.session_state.filter_coeffs = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

# ============================================================
# SIDEBAR — FILE LOADING & NOISE TYPE SELECTION
# ============================================================

with st.sidebar:
    st.title("🫀 ECG Filter Lab")
    st.markdown("---")

    # --- File Loading Section ---
    st.subheader("📁 Load Signal")

    load_method = st.radio(
        "Input method",
        ["Browse Project Data", "Upload File"],
        horizontal=True
    )

    if load_method == "Browse Project Data":
        # List available NPZ files from project
        available_files = list_available_signals(PROJECT_ROOT)

        if available_files:
            # Build noise type -> SNR mapping (only main 4 noise types)
            main_noise_types = ['BASELINE_WANDER', 'PLI', 'EMG', 'MOTION_ARTIFACT']
            noise_snr_map = {nt: set() for nt in main_noise_types}

            for f in available_files:
                noise = f.get('noise_class', 'UNKNOWN')
                # Normalize noise class names
                if noise == 'BW':
                    noise = 'BASELINE_WANDER'
                elif noise == 'MA':
                    noise = 'MOTION_ARTIFACT'
                snr = f.get('snr_db')
                if noise in noise_snr_map and snr is not None:
                    noise_snr_map[noise].add(snr)

            # Filter to only noise types that have data
            noise_types = [nt for nt in main_noise_types if noise_snr_map[nt]]
            # Friendly display names
            noise_display = {
                'BASELINE_WANDER': 'BW — Baseline Wander',
                'PLI': 'PLI — Power Line Interference',
                'EMG': 'EMG — Electromyographic',
                'MOTION_ARTIFACT': 'MA — Motion Artifact',
            }

            # Mode tabs: Single vs Mixed
            mode_tab = st.radio(
                "Signal Type",
                ["Single Noise", "Mixed Noise (Custom)"],
                horizontal=True,
                help="Single: one noise type. Mixed: combine multiple noise types at different SNRs."
            )

            if mode_tab == "Single Noise":
                # --- SINGLE NOISE MODE ---
                selected_noise = st.selectbox(
                    "Noise Type",
                    options=noise_types,
                    format_func=lambda x: noise_display.get(x, x),
                    index=0,
                    key="single_noise_type"
                )

                available_snrs = sorted(noise_snr_map.get(selected_noise, []), reverse=True)
                selected_snr = st.selectbox(
                    "SNR (dB)",
                    options=available_snrs,
                    index=0,
                    key="single_snr"
                )

                matching_files = [
                    f for f in available_files
                    if f.get('noise_class') == selected_noise and f.get('snr_db') == selected_snr
                ]

                if matching_files:
                    file_info = matching_files[0]
                    st.caption(f"📄 {file_info['name']} — {file_info['n_samples']} samples, {file_info['duration']:.1f}s @ {file_info['sampling_rate']}Hz")

                    if st.button("Load Signal", type="primary", width='stretch'):
                        with st.spinner("Loading signal..."):
                            st.session_state.signal_data = load_signal_file(file_info['path'])
                            st.session_state.filtered_signal = None
                            st.session_state.metrics = None
                            st.session_state.mixed_noise_config = None
                            st.rerun()

            else:  # Mixed Noise Mode
                # --- MIXED NOISE MODE ---
                st.markdown("**Build mixed noise signal:**")

                # Select up to 4 noise components
                num_components = st.number_input("Number of noise components", 1, 4, 2, key="mix_num")

                mixed_config = []
                for i in range(num_components):
                    col1, col2 = st.columns(2)
                    with col1:
                        comp_noise = st.selectbox(
                            f"Component {i+1} Noise",
                            options=noise_types,
                            format_func=lambda x: noise_display.get(x, x),
                            index=min(i, len(noise_types)-1),
                            key=f"mix_noise_{i}"
                        )
                    with col2:
                        comp_snrs = sorted(noise_snr_map.get(comp_noise, []), reverse=True)
                        comp_snr = st.selectbox(
                            f"Component {i+1} SNR",
                            options=comp_snrs,
                            index=0,
                            key=f"mix_snr_{i}"
                        )
                    mixed_config.append({'noise': comp_noise, 'snr': comp_snr})

                # Show summary
                st.caption(" → ".join([f"{noise_display[c['noise']].split(' — ')[0]} @ {c['snr']}dB" for c in mixed_config]))

                if st.button("Load Mixed Signal", type="primary", width='stretch'):
                    progress_bar = st.progress(0, text="Loading components...")
                    status_text = st.empty()

                    # Load each component with progress
                    mixed_signal = create_mixed_signal(mixed_config, available_files, PROJECT_ROOT)

                    for i, comp in enumerate(mixed_config):
                        progress = (i + 1) / len(mixed_config)
                        progress_bar.progress(progress, text=f"Processing {comp['noise']} @ {comp['snr']}dB ({i+1}/{len(mixed_config)})")
                        status_text.text(f"Loaded {comp['noise']} component...")

                    progress_bar.progress(1.0, text="Mixing complete!")
                    status_text.text("Mixed signal ready")

                    if mixed_signal is not None:
                        st.session_state.signal_data = mixed_signal
                        st.session_state.filtered_signal = None
                        st.session_state.metrics = None
                        st.session_state.mixed_noise_config = mixed_config
                        st.rerun()
                    else:
                        st.error("Failed to create mixed signal. Check component availability.")

        else:
            st.warning("No signal files found in project data directories.")

    else:  # Upload File
        uploaded = st.file_uploader(
            "Upload signal file",
            type=["npz", "csv", "dat", "hea"],
            help="NPZ (your format), CSV (time,ecg), or WFDB (.dat+.hea)"
        )
        if uploaded:
            with st.spinner("Loading uploaded file..."):
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                st.session_state.signal_data = load_signal_file(tmp_path)
                st.session_state.filtered_signal = None
                st.session_state.metrics = None
                st.session_state.mixed_noise_config = None
                st.rerun()

    st.markdown("---")

    # --- Auto Filter Application ---
    if st.session_state.signal_data is not None:
        # Auto-detect noise type from metadata
        detected_noise = st.session_state.signal_data.get('noise_class', 'UNKNOWN')
        snr_db = st.session_state.signal_data.get('snr_db', 'N/A')
        mixed_config = st.session_state.signal_data.get('mixed_components', None)

        # Map data noise_class to filter key
        noise_to_filter = {
            'BASELINE_WANDER': 'BW',
            'PLI': 'PLI',
            'EMG': 'EMG',
            'MOTION_ARTIFACT': 'MA',
            'BW': 'BW',
            'MA': 'MA',
        }

        # Filter descriptions for display
        filter_descriptions = {
            'BW': 'HPF 0.5Hz (4th order Butterworth)',
            'PLI': 'Notch 50Hz (Q=35)',
            'EMG': 'db6 Wavelet L6 + Universal Threshold',
            'MA': 'HPF 1.0Hz (4th order Butterworth)',
        }

        # Determine filters to apply
        if mixed_config:
            # Mixed noise: apply cascade of all component filters
            filters_to_apply = []
            for comp in mixed_config:
                comp_noise = comp['noise']
                comp_filter = noise_to_filter.get(comp_noise)
                if comp_filter and comp_filter not in filters_to_apply:
                    filters_to_apply.append(comp_filter)
            auto_filters = filters_to_apply
            # Build signal_id for mixed noise
            parts = []
            for c in mixed_config:
                parts.append(f"{c['noise']}@{c['snr']}dB")
            signal_id = f"MIXED_{'_'.join(parts)}"
        else:
            # Single noise: single filter
            auto_filter = noise_to_filter.get(detected_noise, 'BW')
            auto_filters = [auto_filter]
            signal_id = f"{detected_noise}_{snr_db}"

        # Auto-apply filter cascade on signal load
        if st.session_state.get('last_auto_filtered_signal') != signal_id:
            with st.spinner(f"Auto-applying {' → '.join(auto_filters)} filter cascade..."):
                noisy_ecg = st.session_state.signal_data['noisy_ecg']
                fs = st.session_state.signal_data.get('sampling_rate', 128.0)

                # Apply filters in cascade
                current_signal = noisy_ecg
                applied_coeffs = {}
                for f in auto_filters:
                    coeffs = load_filter_coeffs(f, PROJECT_ROOT)
                    if coeffs is not None:
                        current_signal = apply_filter(f, current_signal, fs, PROJECT_ROOT)
                        applied_coeffs[f] = coeffs

                st.session_state.filtered_signal = current_signal
                st.session_state.filter_coeffs = applied_coeffs  # Dict of all applied filters
                st.session_state.selected_noise_type = ' + '.join(auto_filters)

                # Compute metrics if clean reference available
                clean_ecg = st.session_state.signal_data.get('clean_ecg')
                if clean_ecg is not None:
                    st.session_state.metrics = compute_all_metrics(clean_ecg, noisy_ecg, current_signal, fs)

                st.session_state.last_auto_filtered_signal = signal_id
                st.rerun()

        # Display applied filter info
        st.subheader("🎯 Applied Filter Cascade (Auto-Detected)")
        col1, col2 = st.columns([2, 1])
        with col1:
            if mixed_config:
                comp_str = " + ".join([f"{noise_to_filter[c['noise']]}@{c['snr']}dB" for c in mixed_config])
                st.info(f"**Mixed Signal:** {comp_str}")
            else:
                st.info(f"**Signal:** {detected_noise} | **SNR:** {snr_db} dB")
            filter_str = " → ".join([f"{f} ({filter_descriptions.get(f, '')})" for f in auto_filters])
            st.success(f"**Filter Cascade:** {filter_str}")
        with col2:
            if st.button("🔄 Re-Apply", width='stretch'):
                st.session_state.last_auto_filtered_signal = None
                st.rerun()

        # Manual override (expandable)
        with st.expander("🔧 Manual Filter Override"):
            filter_options = {
                'BW': 'Baseline Wander → HPF 0.5Hz',
                'PLI': 'Power Line Interference → Notch 50Hz',
                'EMG': 'Electromyographic → db6 Wavelet L6',
                'MA': 'Motion Artifact → HPF 1.0Hz',
            }
            # Default to first filter in cascade for manual override
            default_manual = auto_filters[0] if auto_filters else 'BW'
            manual_filter = st.selectbox(
                "Choose different filter",
                options=list(filter_options.keys()),
                format_func=lambda k: f"{k} — {filter_options[k]}",
                index=list(filter_options.keys()).index(default_manual) if default_manual in filter_options else 0
            )
            if st.button("Apply Manual Filter", type="secondary", width='stretch'):
                with st.spinner(f"Loading {manual_filter} filter and applying..."):
                    coeffs = load_filter_coeffs(manual_filter, PROJECT_ROOT)
                    if coeffs is not None:
                        noisy_ecg = st.session_state.signal_data['noisy_ecg']
                        fs = st.session_state.signal_data.get('sampling_rate', 128.0)
                        filtered = apply_filter(manual_filter, noisy_ecg, fs, PROJECT_ROOT)
                        st.session_state.filtered_signal = filtered
                        st.session_state.filter_coeffs = coeffs
                        st.session_state.selected_noise_type = manual_filter
                        st.session_state.last_auto_filtered_signal = f"manual_{manual_filter}"

                        clean_ecg = st.session_state.signal_data.get('clean_ecg')
                        if clean_ecg is not None:
                            st.session_state.metrics = compute_all_metrics(clean_ecg, noisy_ecg, filtered, fs)

                        st.success(f"{manual_filter} filter applied!")
                        st.rerun()
                    else:
                        st.error(f"Could not load filter coefficients for {manual_filter}")

        # Show filter details
        if st.session_state.filter_coeffs is not None:
            st.markdown("---")
            st.subheader("🔧 Filter Details")
            info = get_filter_info(st.session_state.selected_noise_type, st.session_state.filter_coeffs)
            for k, v in info.items():
                st.text(f"{k}: {v}")

    st.markdown("---")
    st.caption("ECG Filter Lab — Intelligent ECG Denoising Project")

# ============================================================
# MAIN CONTENT AREA
# ============================================================

# Title
st.title("ECG Filter Lab — Signal Analysis & Filtering")

if st.session_state.signal_data is None:
    # Welcome / empty state
    st.markdown("""
    ### Welcome to ECG Filter Lab

    **Workflow:**
    1. **Load a signal** from the sidebar (browse project data or upload)
    2. **Select noise type** — auto-detected from file metadata
    3. **Apply pre-designed filter** — loads saved SOS coefficients from filter pipelines
    4. **Analyze results** — time domain, frequency response, zoom, metrics

    **Supported formats:**
    - **NPZ** (project format): `noisy_ecg`, `clean_ecg`, `time`, `sampling_rate`, `noise_class`, `snr_db`
    - **CSV**: columns `time`, `ecg` (or `ecg1_mV`)
    - **WFDB**: `.dat` + `.hea` pairs

    **Available pre-designed filters:**
    - **BW** — 4th-order Butterworth HPF @ 0.5 Hz
    - **PLI** — 2nd-order IIR Notch @ 50 Hz, Q=35
    - **EMG** — db6 Wavelet Level 6 + Universal Threshold (Non-QRS)
    - **MA** — 4th-order Butterworth HPF @ 1.0 Hz

    ---
    *Select a signal from the sidebar to begin.*
    """)

    # Show available project data summary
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
                'Location': f['folder']
            } for f in available_files])
            st.dataframe(df, width='stretch', hide_index=True)
        else:
            st.write("No data files found.")

else:
    # --- SIGNAL LOADED: Display signal info and tabs ---
    data = st.session_state.signal_data
    noisy_ecg = data['noisy_ecg']
    clean_ecg = data.get('clean_ecg')
    time = data.get('time')
    fs = data.get('sampling_rate', 128.0)
    noise_class = data.get('noise_class', 'UNKNOWN')
    snr_db = data.get('snr_db', 'N/A')

    # Generate time array if not present
    if time is None:
        time = np.arange(len(noisy_ecg)) / fs

    # Header info bar
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Noise Type", noise_class)
    col2.metric("SNR (dB)", snr_db)
    col3.metric("Sampling Rate", f"{fs} Hz")
    col4.metric("Samples", len(noisy_ecg))
    col5.metric("Duration", f"{len(noisy_ecg)/fs:.1f} s")

    st.markdown("---")

    # Tabs for different views
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📈 Time Domain",
        "📊 Frequency Response",
        "🔍 Zoom (QRS)",
        "🔀 Overlay Toggle",
        "📈 Spectrogram",
        "📋 Metrics",
        "🔧 Filter Coefficients"
    ])

    # --- TAB 1: Time Domain Comparison ---
    with tab1:
        st.subheader("Time Domain Comparison")

        view_mode = st.radio("View Mode", ["Separate Panels", "Overlay Toggle"], horizontal=True)

        if st.session_state.filtered_signal is not None:
            filtered = st.session_state.filtered_signal
            if view_mode == "Separate Panels":
                fig = plot_time_comparison(time, clean_ecg, noisy_ecg, filtered, noise_class, snr_db)
            else:
                fig = plot_overlay_toggle(time, clean_ecg, noisy_ecg, filtered, noise_class, snr_db)
            st.plotly_chart(fig, width='stretch')
        else:
            # Show clean + noisy only
            if view_mode == "Separate Panels":
                fig = plot_time_comparison(time, clean_ecg, noisy_ecg, None, noise_class, snr_db)
            else:
                fig = plot_overlay_toggle(time, clean_ecg, noisy_ecg, None, noise_class, snr_db)
            st.plotly_chart(fig, width='stretch')
            st.info("Apply a filter from the sidebar to see filtered output.")

    # --- TAB 2: Frequency Response ---
    with tab2:
        st.subheader("Frequency Response Analysis")

        col_left, col_right = st.columns([2, 1])

        with col_left:
            # Signal PSD
            fig_psd = plot_signal_psd(noisy_ecg, fs, clean_ecg,
                                       st.session_state.filtered_signal if st.session_state.filtered_signal is not None else None)
            st.plotly_chart(fig_psd, width='stretch')

        with col_right:
            # Filter frequency response (if SOS filter(s) loaded)
            if st.session_state.filter_coeffs is not None:
                coeffs = st.session_state.filter_coeffs
                if isinstance(coeffs, dict) and 'sos' not in coeffs and any(k != 'sos' for k in coeffs):
                    # Multiple filters (mixed noise cascade)
                    st.markdown("**Filter Cascade Frequency Responses**")
                    for filter_name, filter_coeffs in coeffs.items():
                        if 'sos' in filter_coeffs:
                            with st.expander(f"{filter_name} — {filter_descriptions.get(filter_name, '')}", expanded=True):
                                fig_fr = plot_frequency_response(filter_coeffs['sos'], fs, filter_name)
                                st.plotly_chart(fig_fr, width='stretch')
                elif 'sos' in coeffs:
                    # Single SOS filter
                    fig_fr = plot_frequency_response(coeffs['sos'], fs, st.session_state.selected_noise_type)
                    st.plotly_chart(fig_fr, width='stretch')
                else:
                    st.info(f"{st.session_state.selected_noise_type} uses wavelet denoising — no SOS frequency response.")
            else:
                st.info("Load a filter to see its frequency response.")

    # --- TAB 3: Zoom (QRS Morphology) ---
    with tab3:
        st.subheader("QRS Morphology Zoom (2–5 seconds)")

        zoom_mode = st.radio("Zoom Mode", ["Basic", "With R-Peak Markers"], horizontal=True)

        if st.session_state.filtered_signal is not None:
            filtered = st.session_state.filtered_signal
            if zoom_mode == "With R-Peak Markers":
                fig_zoom = plot_zoom_with_markers(time, clean_ecg, filtered, noisy_ecg,
                                                  st.session_state.selected_noise_type, fs)
            else:
                fig_zoom = plot_zoom(time, clean_ecg, filtered,
                                     st.session_state.selected_noise_type)
            st.plotly_chart(fig_zoom, width='stretch')
        else:
            st.info("Apply a filter to see QRS morphology comparison.")
            if zoom_mode == "With R-Peak Markers":
                fig_zoom = plot_zoom_with_markers(time, clean_ecg, noisy_ecg, noisy_ecg,
                                                  "Noisy (No Filter)", fs)
            else:
                fig_zoom = plot_zoom(time, clean_ecg, noisy_ecg, "Noisy (No Filter)")
            st.plotly_chart(fig_zoom, width='stretch')

    # --- TAB 4: Overlay Toggle ---
    with tab4:
        st.subheader("Overlay Toggle (Single Plot)")

        if st.session_state.filtered_signal is not None:
            filtered = st.session_state.filtered_signal
            fig_overlay = plot_overlay_toggle(time, clean_ecg, noisy_ecg, filtered, noise_class, snr_db)
            st.plotly_chart(fig_overlay, width='stretch')
            st.caption("Click legend items to toggle trace visibility. Residual trace is hidden by default (click to show).")
        else:
            fig_overlay = plot_overlay_toggle(time, clean_ecg, noisy_ecg, None, noise_class, snr_db)
            st.plotly_chart(fig_overlay, width='stretch')
            st.info("Apply a filter to see filtered overlay and residual.")

    # --- TAB 5: Spectrogram ---
    with tab5:
        st.subheader("Spectrogram (Time-Frequency Analysis)")

        spec_signal = st.radio("Signal to Analyze", ["Noisy", "Filtered", "Clean", "Residual"],
                               horizontal=True, key="spec_signal")

        if spec_signal == "Noisy":
            sig = noisy_ecg
            spec_title = f"Spectrogram — Noisy ({noise_class})"
        elif spec_signal == "Filtered" and st.session_state.filtered_signal is not None:
            sig = st.session_state.filtered_signal
            spec_title = f"Spectrogram — Filtered ({st.session_state.selected_noise_type})"
        elif spec_signal == "Clean" and clean_ecg is not None:
            sig = clean_ecg
            spec_title = "Spectrogram — Clean ECG"
        elif spec_signal == "Residual" and st.session_state.filtered_signal is not None:
            sig = noisy_ecg - st.session_state.filtered_signal
            spec_title = "Spectrogram — Residual (Noisy - Filtered)"
        else:
            sig = noisy_ecg
            spec_title = f"Spectrogram — Noisy ({noise_class})"

        if sig is not None:
            fig_spec = plot_spectrogram(sig, fs, title=spec_title, max_freq=60)
            st.plotly_chart(fig_spec, width='stretch')
        else:
            st.info("Signal not available for selected option.")

    # --- TAB 6: Metrics ---
    with tab6:
        st.subheader("Quality Metrics")

        if st.session_state.metrics is not None:
            m = st.session_state.metrics

            # Key metrics row
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            mcol1.metric("Input SNR", f"{m['snr_in_db']:.2f} dB")
            mcol2.metric("Output SNR", f"{m['snr_out_db']:.2f} dB")
            mcol3.metric("SNR Improvement", f"{m['snr_improvement_db']:+.2f} dB")
            mcol4.metric("Correlation (ρ)", f"{m['correlation']:.6f}")

            mcol5, mcol6, mcol7 = st.columns(3)
            mcol5.metric("MSE", f"{m['mse']:.6f}")
            mcol6.metric("PRD", f"{m['prd']:.2f}%")
            mcol7.metric("RMSE", f"{np.sqrt(m['mse']):.6f}")

            # Detailed table
            st.markdown("### Detailed Metrics Table")
            df_metrics = format_metrics_table(m)
            st.dataframe(df_metrics, width='stretch', hide_index=True)

            # Per-filter comparison (if multiple filters applied - future enhancement)
            # For now, show interpretation
            st.markdown("### Interpretation")
            if m['snr_improvement_db'] > 3:
                st.success(f"✅ **Good improvement** (+{m['snr_improvement_db']:.1f} dB) — filter effectively removes {noise_class} noise.")
            elif m['snr_improvement_db'] > 0:
                st.warning(f"⚠️ **Modest improvement** (+{m['snr_improvement_db']:.1f} dB) — filter helps but residual noise remains.")
            else:
                st.error(f"❌ **No improvement** ({m['snr_improvement_db']:.1f} dB) — filter may be attenuating signal components.")

            if m['correlation'] > 0.99:
                st.success(f"✅ **Excellent morphology preservation** (ρ={m['correlation']:.4f})")
            elif m['correlation'] > 0.95:
                st.warning(f"⚠️ **Good morphology preservation** (ρ={m['correlation']:.4f})")
            else:
                st.error(f"❌ **Morphology distortion** (ρ={m['correlation']:.4f})")

        else:
            st.info("Apply a filter with clean reference available to compute metrics.")

    # --- TAB 7: Filter Coefficients ---
    with tab7:
        st.subheader("Filter Configuration")

        if st.session_state.filter_coeffs is not None:
            coeffs = st.session_state.filter_coeffs
            noise_type = st.session_state.selected_noise_type

            # Check if it's a cascade of multiple filters (dict of dicts)
            is_cascade = isinstance(coeffs, dict) and 'sos' not in coeffs and any(isinstance(v, dict) for v in coeffs.values())

            if is_cascade:
                # Multiple filters cascade (mixed noise)
                st.markdown(f"**Filter Cascade:** {noise_type}")
                st.markdown("---")

                for filter_name, filter_coeffs in coeffs.items():
                    with st.expander(f"🔧 {filter_name} — {filter_descriptions.get(filter_name, '')}", expanded=True):
                        if 'sos' in filter_coeffs:
                            sos = filter_coeffs['sos']
                            st.markdown(f"**{filter_name}:** {sos.shape[0]} biquad section(s) | **fs:** {filter_coeffs.get('fs', fs)} Hz")

                            import pandas as pd
                            sos_df = pd.DataFrame(sos, columns=['b0', 'b1', 'b2', 'a0', 'a1', 'a2'])
                            sos_df.index.name = 'Section'
                            st.dataframe(sos_df, width='stretch')

                            # Download buttons
                            col_dl1, col_dl2 = st.columns(2)
                            with col_dl1:
                                csv = sos_df.to_csv(index=True)
                                st.download_button(
                                    f"Download {filter_name} SOS (CSV)",
                                    csv,
                                    f"{filter_name}_sos_coeffs.csv",
                                    "text/csv",
                                    key=f"csv_{filter_name}"
                                )
                            with col_dl2:
                                import io
                                buf = io.BytesIO()
                                np.savez(buf, sos=sos, **{k:v for k,v in filter_coeffs.items() if k != 'sos'})
                                st.download_button(
                                    f"Download {filter_name} NPZ",
                                    buf.getvalue(),
                                    f"{filter_name}_coeffs.npz",
                                    "application/octet-stream",
                                    key=f"npz_{filter_name}"
                                )
                        else:
                            st.markdown(f"**{filter_name}** — Wavelet Denoising")
                            st.json({k: v for k, v in filter_coeffs.items() if not isinstance(v, np.ndarray)})

            elif 'sos' in coeffs:
                # Single SOS filter
                sos = coeffs['sos']
                st.markdown(f"**Filter:** {noise_type} | **Sections:** {sos.shape[0]} biquad(s) | **fs:** {coeffs.get('fs', fs)} Hz")

                import pandas as pd
                sos_df = pd.DataFrame(sos, columns=['b0', 'b1', 'b2', 'a0', 'a1', 'a2'])
                sos_df.index.name = 'Section'
                st.dataframe(sos_df, width='stretch')

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    csv = sos_df.to_csv(index=True)
                    st.download_button(
                        "Download SOS Coefficients (CSV)",
                        csv,
                        f"{noise_type}_sos_coeffs.csv",
                        "text/csv"
                    )
                with col_dl2:
                    import io
                    buf = io.BytesIO()
                    np.savez(buf, sos=sos, **{k:v for k,v in coeffs.items() if k != 'sos'})
                    st.download_button(
                        "Download Full NPZ",
                        buf.getvalue(),
                        f"{noise_type}_coeffs.npz",
                        "application/octet-stream"
                    )
            else:
                # Wavelet-based filter (EMG)
                st.markdown(f"**Filter:** {noise_type} — Wavelet Denoising")
                st.json({k: v for k, v in coeffs.items() if not isinstance(v, np.ndarray)})

                import io
                buf = io.BytesIO()
                np.savez(buf, **coeffs)
                st.download_button(
                    "Download Config NPZ",
                    buf.getvalue(),
                    f"{noise_type}_config.npz",
                    "application/octet-stream"
                )
        else:
            st.info("Load a filter to inspect its coefficients.")

