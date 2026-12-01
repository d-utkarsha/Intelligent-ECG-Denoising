"""
==============================================================================
Plotting Utilities — AI-Integrated Filter Lab
==============================================================================

Plotly visualizations for the AI-integrated filter lab:
- Time domain comparison
- Frequency response
- QRS zoom
- Overlay toggle
- Spectrogram
- Metrics table
- Filter coefficients

Author: Intelligent ECG Denoising project
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal
from typing import Optional, Dict, Any, List


# ---------------------------------------------------------------------------
# Time Domain Comparison
# ---------------------------------------------------------------------------
def plot_time_comparison(
    time: np.ndarray,
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    noise_class: str,
    snr_db: Optional[float],
) -> go.Figure:
    """Time domain: clean vs noisy vs filtered (3 panels or 2 panels).

    Panel titles are always correct:
      - Clean available: Panel 1 = Clean, Panel 2 = Noisy, Panel 3 = Filtered
      - No clean: Panel 1 = Noisy, Panel 2 = Filtered
      - No filtered: Panel 1 = Clean (if available), Panel 2 = Noisy
    """
    has_clean = clean is not None
    has_filtered = filtered is not None

    # Build titles dynamically — Noisy is ALWAYS shown
    titles = []
    if has_clean:
        titles.append("Clean ECG Reference")
    titles.append("Noisy ECG Input")
    if has_filtered:
        titles.append("Filtered Output (AI-Selected Cascade)")

    n_rows = len(titles)
    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=titles,
    )

    row = 1

    # Panel: Clean (if available)
    if has_clean:
        fig.add_trace(
            go.Scatter(x=time, y=clean, mode='lines', name='Clean',
                       line=dict(color='black', width=1)),
            row=row, col=1
        )
        fig.update_yaxes(title_text="Amplitude (mV)", row=row, col=1)
        row += 1

    # Panel: Noisy (always shown)
    fig.add_trace(
        go.Scatter(x=time, y=noisy, mode='lines', name='Noisy',
                   line=dict(color='red', width=1)),
        row=row, col=1
    )
    snr_str = f" (SNR: {snr_db} dB)" if snr_db is not None else ""
    fig.update_yaxes(title_text="Amplitude (mV)", row=row, col=1)
    row += 1

    # Panel: Filtered (if available)
    if has_filtered:
        fig.add_trace(
            go.Scatter(x=time, y=filtered, mode='lines', name='Filtered',
                       line=dict(color='blue', width=1)),
            row=row, col=1
        )
        fig.update_yaxes(title_text="Amplitude (mV)", row=row, col=1)

    fig.update_xaxes(title_text="Time (s)", row=n_rows, col=1)

    fig.update_layout(
        title=f"Time Domain — Noise: {noise_class}{snr_str}",
        height=700 if n_rows == 3 else 500,
        showlegend=False,
        template="plotly_white",
    )
    return fig


def plot_overlay_toggle(
    time: np.ndarray,
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    noise_class: str,
    snr_db: Optional[float],
) -> go.Figure:
    """Overlay toggle: noisy vs filtered on same axes."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(x=time, y=noisy, mode='lines', name='Noisy',
                   line=dict(color='red', width=1), opacity=0.7)
    )

    if filtered is not None:
        fig.add_trace(
            go.Scatter(x=time, y=filtered, mode='lines', name='Filtered (AI Cascade)',
                       line=dict(color='blue', width=1), opacity=0.8)
        )

    if clean is not None:
        fig.add_trace(
            go.Scatter(x=time, y=clean, mode='lines', name='Clean Reference',
                       line=dict(color='black', width=1), opacity=0.5)
        )

    snr_str = f" (SNR: {snr_db} dB)" if snr_db is not None else ""
    fig.update_layout(
        title=f"Overlay — Noise: {noise_class}{snr_str}",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (mV)",
        height=500,
        template="plotly_white",
        legend=dict(x=0.02, y=0.98),
    )
    return fig


# ---------------------------------------------------------------------------
# Frequency Response
# ---------------------------------------------------------------------------
def plot_frequency_response(
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    fs: float,
    filter_chain: List[str],
    noise_class: str,
) -> go.Figure:
    """Frequency response: PSDs of noisy vs filtered, plus filter magnitude."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=[
            "Signal Power Spectral Density",
            "Filter Magnitude Response (if SOS-based)",
        ],
    )

    # PSD of noisy
    f_noisy, Pxx_noisy = signal.welch(noisy, fs=fs, nperseg=min(1024, len(noisy)))
    fig.add_trace(
        go.Scatter(x=f_noisy, y=10 * np.log10(Pxx_noisy + 1e-12),
                   mode='lines', name='Noisy PSD', line=dict(color='red', width=1)),
        row=1, col=1
    )

    # PSD of filtered
    if filtered is not None:
        f_filt, Pxx_filt = signal.welch(filtered, fs=fs, nperseg=min(1024, len(filtered)))
        fig.add_trace(
            go.Scatter(x=f_filt, y=10 * np.log10(Pxx_filt + 1e-12),
                       mode='lines', name='Filtered PSD', line=dict(color='blue', width=1)),
            row=1, col=1
        )

    fig.update_yaxes(title_text="PSD (dB/Hz)", row=1, col=1)

    # Filter magnitude (for SOS-based filters)
    if filtered is not None and filter_chain:
        # Show combined frequency response of first SOS filter if available
        try:
            from filter_bank import load_hpf_coeffs, load_notch_coeffs, load_ma_coeffs
            sos_list = []
            for fk in filter_chain:
                if fk == 'HPF_BW':
                    sos_list.append(load_hpf_coeffs()['sos'])
                elif fk == 'NOTCH_PLI':
                    sos_list.append(load_notch_coeffs()['sos'])
                elif fk == 'HPF_MA':
                    sos_list.append(load_ma_coeffs()['sos'])

            if sos_list:
                combined_sos = np.vstack(sos_list)
                w, h = signal.sosfreqz(combined_sos, worN=2048, fs=fs)
                fig.add_trace(
                    go.Scatter(x=w, y=20 * np.log10(np.abs(h) + 1e-12),
                               mode='lines', name='Filter Magnitude',
                               line=dict(color='green', width=2)),
                    row=2, col=1
                )
        except Exception:
            pass

    fig.update_yaxes(title_text="Magnitude (dB)", row=2, col=1)
    fig.update_xaxes(title_text="Frequency (Hz)", row=2, col=1)

    fig.update_layout(
        title=f"Frequency Response — { ' → '.join(filter_chain) if filter_chain else 'No Filter' }",
        height=600,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# QRS Zoom
# ---------------------------------------------------------------------------
def plot_zoom(
    time: np.ndarray,
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    noise_class: str,
    snr_db: Optional[float],
    zoom_start: float = 2.0,
    zoom_end: float = 5.0,
) -> go.Figure:
    """QRS morphology zoom window."""
    fs = 128.0  # default, will be overridden if time array available
    start_idx = int(zoom_start * fs)
    end_idx = int(zoom_end * fs)

    # Clamp to signal length
    n = len(time)
    start_idx = max(0, min(start_idx, n - 1))
    end_idx = max(start_idx + 1, min(end_idx, n))

    t_zoom = time[start_idx:end_idx]
    noisy_z = noisy[start_idx:end_idx]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(x=t_zoom, y=noisy_z, mode='lines', name='Noisy',
                   line=dict(color='red', width=1))
    )

    if filtered is not None:
        filtered_z = filtered[start_idx:end_idx]
        fig.add_trace(
            go.Scatter(x=t_zoom, y=filtered_z, mode='lines', name='Filtered',
                       line=dict(color='blue', width=1))
        )

    if clean is not None:
        clean_z = clean[start_idx:end_idx]
        fig.add_trace(
            go.Scatter(x=t_zoom, y=clean_z, mode='lines', name='Clean',
                       line=dict(color='black', width=1), opacity=0.6)
        )

    snr_str = f" (SNR: {snr_db} dB)" if snr_db is not None else ""
    fig.update_layout(
        title=f"QRS Zoom ({zoom_start}-{zoom_end}s) — Noise: {noise_class}{snr_str}",
        xaxis_title="Time (s)",
        yaxis_title="Amplitude (mV)",
        height=500,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Spectrogram
# ---------------------------------------------------------------------------
def plot_spectrogram(
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    fs: float,
    noise_class: str,
) -> go.Figure:
    """Spectrogram: time-frequency view of noisy vs filtered."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=["Noisy Spectrogram", "Filtered Spectrogram"],
    )

    # Noisy spectrogram
    f_noisy, t_noisy, Sxx_noisy = signal.spectrogram(noisy, fs=fs, nperseg=256)
    fig.add_trace(
        go.Heatmap(
            x=t_noisy, y=f_noisy,
            z=10 * np.log10(Sxx_noisy + 1e-12),
            colorscale='Viridis',
            name='Noisy',
            showscale=False,
        ),
        row=1, col=1
    )

    # Filtered spectrogram
    if filtered is not None:
        f_filt, t_filt, Sxx_filt = signal.spectrogram(filtered, fs=fs, nperseg=256)
        fig.add_trace(
            go.Heatmap(
                x=t_filt, y=f_filt,
                z=10 * np.log10(Sxx_filt + 1e-12),
                colorscale='Viridis',
                name='Filtered',
                showscale=True,
                colorbar=dict(title="Power (dB)"),
            ),
            row=2, col=1
        )

    fig.update_yaxes(title_text="Frequency (Hz)", row=1, col=1)
    fig.update_yaxes(title_text="Frequency (Hz)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)

    fig.update_layout(
        title=f"Spectrogram — Noise: {noise_class}",
        height=600,
        template="plotly_white",
    )
    return fig


# ---------------------------------------------------------------------------
# Filter Coefficients Display
# ---------------------------------------------------------------------------
def plot_filter_coefficients(
    coeffs: Optional[Dict],
    filter_key: str,
) -> go.Figure:
    """Display filter coefficients as a table-like figure."""
    fig = go.Figure()

    if coeffs is None:
        fig.add_annotation(
            text="No filter coefficients available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(title="Filter Coefficients", height=400, template="plotly_white")
        return fig

    if filter_key in ('HPF_BW', 'NOTCH_PLI', 'HPF_MA') and 'sos' in coeffs:
        sos = coeffs['sos']
        n_sections = sos.shape[0]

        # Create a table-like display
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=['Section', 'b0', 'b1', 'b2', 'a0', 'a1', 'a2'],
                fill_color='navy',
                align='left',
                font=dict(color='white', size=12)
            ),
            cells=dict(
                values=[
                    list(range(n_sections)),
                    [f"{sos[i, 0]:.6f}" for i in range(n_sections)],
                    [f"{sos[i, 1]:.6f}" for i in range(n_sections)],
                    [f"{sos[i, 2]:.6f}" for i in range(n_sections)],
                    [f"{sos[i, 3]:.6f}" for i in range(n_sections)],
                    [f"{sos[i, 4]:.6f}" for i in range(n_sections)],
                    [f"{sos[i, 5]:.6f}" for i in range(n_sections)],
                ],
                fill_color='lightgray',
                align='left',
                font=dict(size=11)
            ))
        ])
        fig.update_layout(
            title=f"SOS Coefficients — {filter_key} ({n_sections} sections)",
            height=300,
            template="plotly_white",
        )
    else:
        # Wavelet or other config — show as text
        fig.add_annotation(
            text=f"<b>{filter_key}</b><br>" +
                 "<br>".join([f"{k}: {v}" for k, v in coeffs.items()
                              if k not in ('sos',)]),
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
        fig.update_layout(title=f"Filter Config — {filter_key}", height=400, template="plotly_white")

    return fig