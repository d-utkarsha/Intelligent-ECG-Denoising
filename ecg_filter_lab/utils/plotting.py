#!/usr/bin/env python3
"""
====================================================================
Plotting Utilities — Plotly interactive visualizations
====================================================================
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal
from typing import Optional, Dict, Any

# Theme-aware colors (visible in both light and dark mode)
COLORS = {
    'clean': '#2E86C1',      # Blue - clean/reference
    'noisy': '#E74C3C',      # Red - noisy
    'filtered': '#27AE60',   # Green - filtered output
    'grid': 'rgba(128,128,128,0.2)',
    'text': '#2C3E50',
}


# ============================================================
# TIME DOMAIN COMPARISON
# ============================================================

def plot_time_comparison(
    time: np.ndarray,
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    noise_type: str,
    snr_db: Optional[float] = None
) -> go.Figure:
    """
    Create 3-panel time domain plot: Clean | Noisy | Filtered
    """
    n_rows = 3 if filtered is not None else 2
    row_heights = [0.33, 0.33, 0.34] if filtered is not None else [0.5, 0.5]

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            "Clean ECG (Reference)" if clean is not None else "Signal",
            f"Noisy ECG ({noise_type}" + (f" + {snr_db} dB SNR" if snr_db else "") + ")",
            f"Filtered Output ({noise_type} Filter)" if filtered is not None else ""
        )[:n_rows],
        row_heights=row_heights
    )

    # Clean signal
    if clean is not None:
        fig.add_trace(
            go.Scatter(x=time, y=clean, mode='lines', name='Clean',
                       line=dict(color=COLORS['clean'], width=0.7),
                       hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'),
            row=1, col=1
        )

    # Noisy signal
    fig.add_trace(
        go.Scatter(x=time, y=noisy, mode='lines', name=f'Noisy ({noise_type})',
                   line=dict(color=COLORS['noisy'], width=0.7),
                   hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'),
        row=2, col=1
    )

    # Filtered signal
    if filtered is not None:
        fig.add_trace(
            go.Scatter(x=time, y=filtered, mode='lines', name='Filtered',
                       line=dict(color=COLORS['filtered'], width=0.7),
                       hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'),
            row=3, col=1
        )

    # Update layout
    fig.update_xaxes(
        title_text="Time (seconds)",
        row=n_rows, col=1,
        gridcolor=COLORS['grid'],
        zerolinecolor=COLORS['grid']
    )
    fig.update_yaxes(
        title_text="Amplitude (mV)",
        gridcolor=COLORS['grid'],
        zerolinecolor=COLORS['grid']
    )
    fig.update_layout(
        height=600,
        showlegend=False,
        hovermode='x unified',
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    return fig


# ============================================================
# FREQUENCY RESPONSE
# ============================================================

def plot_frequency_response(
    sos: np.ndarray,
    fs: float,
    noise_type: str
) -> go.Figure:
    """
    Plot filter frequency response (magnitude + phase).
    """
    # Compute frequency response
    w, h = signal.sosfreqz(sos, worN=4096, fs=fs)
    mag_db = 20 * np.log10(np.abs(h) + 1e-12)
    phase = np.unwrap(np.angle(h))

    # Determine cutoff/center frequency for annotation
    fc_map = {'BW': 0.5, 'PLI': 50.0, 'MA': 1.0, 'MOTION_ARTIFACT': 1.0}
    fc = fc_map.get(noise_type, None)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(f"Magnitude Response — {noise_type} Filter", "Phase Response"),
        row_heights=[0.6, 0.4]
    )

    # Magnitude
    fig.add_trace(
        go.Scatter(x=w, y=mag_db, mode='lines', name='Magnitude',
                   line=dict(color=COLORS['clean'], width=1.5),
                   hovertemplate='Freq: %{x:.2f} Hz<br>Magnitude: %{y:.1f} dB<extra></extra>'),
        row=1, col=1
    )

    # Annotate cutoff/center
    if fc:
        fig.add_vline(x=fc, line_dash="dash", line_color=COLORS['noisy'],
                      annotation_text=f"fc = {fc} Hz", annotation_position="top",
                      row=1, col=1)
        fig.add_hline(y=-3, line_dash="dot", line_color=COLORS['grid'], opacity=0.7, row=1, col=1)

    # For notch, show bandwidth
    if noise_type == 'PLI':
        q = 35
        bw = fc / q
        fig.add_vline(x=fc - bw/2, line_dash="dot", line_color=COLORS['filtered'], opacity=0.7,
                      annotation_text=f"±3dB BW", row=1, col=1)
        fig.add_vline(x=fc + bw/2, line_dash="dot", line_color=COLORS['filtered'], opacity=0.7, row=1, col=1)

    fig.update_yaxes(title_text="Magnitude (dB)", range=[-80, 5], row=1, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_xaxes(range=[0, fs/2], row=1, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])

    # Phase
    fig.add_trace(
        go.Scatter(x=w, y=phase, mode='lines', name='Phase',
                   line=dict(color=COLORS['filtered'], width=1.5),
                   hovertemplate='Freq: %{x:.2f} Hz<br>Phase: %{y:.2f} rad<extra></extra>'),
        row=2, col=1
    )

    if fc:
        fig.add_vline(x=fc, line_dash="dash", line_color=COLORS['noisy'], row=2, col=1)

    fig.update_xaxes(title_text="Frequency (Hz)", row=2, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_yaxes(title_text="Phase (rad)", row=2, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])

    fig.update_layout(
        height=500,
        showlegend=False,
        hovermode='x unified',
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    return fig


# ============================================================
# SIGNAL PSD COMPARISON
# ============================================================

def plot_signal_psd(
    noisy: np.ndarray,
    fs: float,
    clean: Optional[np.ndarray] = None,
    filtered: Optional[np.ndarray] = None
) -> go.Figure:
    """
    Plot power spectral density comparison.
    """
    from scipy.signal import welch

    # Ensure all inputs are numpy arrays
    def to_array(x):
        if x is None:
            return None
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 0:  # scalar
            arr = arr.reshape(1)
        return arr

    noisy = to_array(noisy)
    clean = to_array(clean) if clean is not None else None
    filtered = to_array(filtered) if filtered is not None else None

    fig = go.Figure()

    def safe_welch(signal, fs, nperseg):
        """Safe wrapper for welch that ensures array output."""
        f, psd = welch(signal, fs, nperseg=nperseg)
        # Ensure psd is array (welch can return scalar for very short signals)
        psd = np.atleast_1d(psd)
        f = np.atleast_1d(f)
        return f, psd

    # Compute PSDs
    nperseg = min(1024, len(noisy)//4) if len(noisy) >= 8 else 8
    f_noisy, psd_noisy = safe_welch(noisy, fs, nperseg)
    fig.add_trace(go.Scatter(
        x=f_noisy, y=10*np.log10(psd_noisy + 1e-12),
        mode='lines', name='Noisy',
        line=dict(color=COLORS['noisy'], width=1),
        hovertemplate='Freq: %{x:.1f} Hz<br>PSD: %{y:.1f} dB<extra></extra>'
    ))

    if clean is not None:
        nperseg = min(1024, len(clean)//4) if len(clean) >= 8 else 8
        f_clean, psd_clean = safe_welch(clean, fs, nperseg)
        fig.add_trace(go.Scatter(
            x=f_clean, y=10*np.log10(psd_clean + 1e-12),
            mode='lines', name='Clean',
            line=dict(color=COLORS['clean'], width=1),
            hovertemplate='Freq: %{x:.1f} Hz<br>PSD: %{y:.1f} dB<extra></extra>'
        ))

    if filtered is not None:
        nperseg = min(1024, len(filtered)//4) if len(filtered) >= 8 else 8
        f_filt, psd_filt = safe_welch(filtered, fs, nperseg)
        fig.add_trace(go.Scatter(
            x=f_filt, y=10*np.log10(psd_filt + 1e-12),
            mode='lines', name='Filtered',
            line=dict(color=COLORS['filtered'], width=1),
            hovertemplate='Freq: %{x:.1f} Hz<br>PSD: %{y:.1f} dB<extra></extra>'
        ))

    # Annotate key frequencies
    fig.add_vline(x=0.5, line_dash="dash", line_color="orange", opacity=0.7,
                  annotation_text="0.5 Hz", annotation_position="top")
    fig.add_vline(x=50, line_dash="dash", line_color=COLORS['noisy'], opacity=0.7,
                  annotation_text="50 Hz", annotation_position="top")

    fig.update_layout(
        title="Power Spectral Density Comparison",
        xaxis_title="Frequency (Hz)",
        yaxis_title="PSD (dB/Hz)",
        xaxis_range=[0, fs/2],
        height=400,
        hovermode='x unified',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
        yaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
    )

    return fig


# ============================================================
# QRS ZOOM (2-5 seconds)
# ============================================================

def plot_zoom(
    time: np.ndarray,
    clean: np.ndarray,
    filtered: np.ndarray,
    noise_type: str
) -> go.Figure:
    """
    Zoom plot for QRS morphology check (2-5 seconds).
    """
    fs = 1.0 / (time[1] - time[0]) if len(time) > 1 else 128.0
    start_idx = int(2 * fs)
    end_idx = min(int(5 * fs), len(time))

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Clean ECG (Reference)", f"Filtered Output — {noise_type} Filter"),
        row_heights=[0.5, 0.5]
    )

    # Clean zoom
    fig.add_trace(
        go.Scatter(
            x=time[start_idx:end_idx], y=clean[start_idx:end_idx],
            mode='lines', name='Clean',
            line=dict(color=COLORS['clean'], width=1.2),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'
        ),
        row=1, col=1
    )

    # Filtered zoom
    fig.add_trace(
        go.Scatter(
            x=time[start_idx:end_idx], y=filtered[start_idx:end_idx],
            mode='lines', name='Filtered',
            line=dict(color=COLORS['filtered'], width=1.2),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'
        ),
        row=2, col=1
    )

    fig.update_xaxes(title_text="Time (seconds)", row=2, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_yaxes(title_text="Amplitude (mV)",
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_layout(
        height=500,
        showlegend=False,
        hovermode='x unified',
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    return fig


# ============================================================
# METRICS TABLE FORMATTING (helper for display)
# ============================================================

def create_metrics_figure(metrics: Dict[str, float]) -> go.Figure:
    """Create a table figure for metrics."""
    import pandas as pd

    df = pd.DataFrame([
        ["Input SNR (dB)", f"{metrics['snr_in_db']:.2f}"],
        ["Output SNR (dB)", f"{metrics['snr_out_db']:.2f}"],
        ["SNR Improvement (dB)", f"{metrics['snr_improvement_db']:+.2f}"],
        ["Correlation (ρ)", f"{metrics['correlation']:.6f}"],
        ["MSE", f"{metrics['mse']:.6f}"],
        ["RMSE", f"{np.sqrt(metrics['mse']):.6f}"],
        ["PRD (%)", f"{metrics['prd']:.2f}"],
    ], columns=["Metric", "Value"])

    fig = go.Figure(data=[go.Table(
        header=dict(values=["Metric", "Value"],
                    fill_color='#2c3e50',
                    font=dict(color='white', size=12),
                    align='left'),
        cells=dict(values=[df["Metric"], df["Value"]],
                   fill_color='#f8f9fa',
                   font=dict(size=11),
                   align='left',
                   height=30)
    )])
    fig.update_layout(title="Quality Metrics", height=350, margin=dict(l=20, r=20, t=40, b=20))
    return fig


# ============================================================
# OVERLAY TOGGLE PLOT (Single plot with visibility toggles)
# ============================================================

def plot_overlay_toggle(
    time: np.ndarray,
    clean: Optional[np.ndarray],
    noisy: np.ndarray,
    filtered: Optional[np.ndarray],
    noise_type: str,
    snr_db: Optional[float] = None
) -> go.Figure:
    """
    Create single overlay plot with visibility toggles via legend.
    """
    fig = go.Figure()

    # Clean signal
    if clean is not None:
        fig.add_trace(go.Scatter(
            x=time, y=clean, mode='lines', name='Clean',
            line=dict(color=COLORS['clean'], width=0.7),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>',
            visible=True
        ))

    # Noisy signal
    fig.add_trace(go.Scatter(
        x=time, y=noisy, mode='lines', name=f'Noisy ({noise_type})',
        line=dict(color=COLORS['noisy'], width=0.7),
        hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>',
        visible=True
    ))

    # Filtered signal
    if filtered is not None:
        fig.add_trace(go.Scatter(
            x=time, y=filtered, mode='lines', name='Filtered',
            line=dict(color=COLORS['filtered'], width=0.7),
            hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>',
            visible=True
        ))

    # Difference (residual) trace - hidden by default
    if filtered is not None and clean is not None:
        diff = noisy - filtered
        fig.add_trace(go.Scatter(
            x=time, y=diff, mode='lines', name='Residual (Noisy - Filtered)',
            line=dict(color='purple', width=0.7, dash='dot'),
            hovertemplate='Time: %{x:.3f}s<br>Residual: %{y:.4f} mV<extra></extra>',
            visible='legendonly'  # Hidden by default, toggle via legend
        ))

    fig.update_layout(
        title=f"ECG Overlay — {noise_type}" + (f" + {snr_db} dB SNR" if snr_db else ""),
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude (mV)",
        height=500,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='rgba(0,0,0,0.2)',
            borderwidth=1
        ),
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
        yaxis=dict(gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid']),
    )

    return fig


# ============================================================
# QRS ZOOM WITH MARKERS
# ============================================================

def detect_r_peaks(ecg: np.ndarray, fs: float = 128.0) -> np.ndarray:
    """Pan-Tompkins R-peak detection."""
    from scipy import signal
    sos_bp = signal.butter(2, [5.0/(fs/2), 15.0/(fs/2)], btype='band', output='sos')
    filtered = signal.sosfiltfilt(sos_bp, ecg)
    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    window_len = int(0.15 * fs)
    integrated = np.convolve(squared, np.ones(window_len)/window_len, mode='same')
    init_len = int(2 * fs)
    threshold = 0.5 * np.max(integrated[:init_len]) if len(integrated) > init_len else 0.5 * np.max(integrated)
    peaks = []
    refractory = int(0.2 * fs)
    last_peak = -refractory
    for i in range(1, len(integrated)-1):
        if integrated[i] > integrated[i-1] and integrated[i] > integrated[i+1]:
            if integrated[i] > threshold and i - last_peak >= refractory:
                peaks.append(i)
                last_peak = i
    return np.array(peaks)


def plot_zoom_with_markers(
    time: np.ndarray,
    clean: np.ndarray,
    filtered: np.ndarray,
    noisy: np.ndarray,
    noise_type: str,
    fs: float = 128.0
) -> go.Figure:
    """
    Zoom plot for QRS morphology check (2-5 seconds) with R-peak markers.
    """
    start_idx = int(2 * fs)
    end_idx = min(int(5 * fs), len(time))

    # Detect R-peaks on filtered signal in zoom region
    zoom_filtered = filtered[start_idx:end_idx]
    r_peaks = detect_r_peaks(zoom_filtered, fs)
    r_peak_times = time[start_idx:end_idx][r_peaks] if len(r_peaks) > 0 else np.array([])

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Clean ECG (Reference)", f"Filtered Output — {noise_type} Filter"),
        row_heights=[0.5, 0.5]
    )

    # Clean zoom
    fig.add_trace(go.Scatter(
        x=time[start_idx:end_idx], y=clean[start_idx:end_idx],
        mode='lines', name='Clean',
        line=dict(color=COLORS['clean'], width=1.2),
        hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'
    ), row=1, col=1)

    # Add R-peak markers on clean
    if len(r_peak_times) > 0:
        fig.add_trace(go.Scatter(
            x=r_peak_times, y=clean[start_idx:end_idx][r_peaks],
            mode='markers', name='R-peaks',
            marker=dict(color='red', size=8, symbol='triangle-up'),
            hovertemplate='R-peak at %{x:.3f}s<extra></extra>'
        ), row=1, col=1)

    # Filtered zoom
    fig.add_trace(go.Scatter(
        x=time[start_idx:end_idx], y=filtered[start_idx:end_idx],
        mode='lines', name='Filtered',
        line=dict(color=COLORS['filtered'], width=1.2),
        hovertemplate='Time: %{x:.3f}s<br>Amplitude: %{y:.4f} mV<extra></extra>'
    ), row=2, col=1)

    # Add R-peak markers on filtered
    if len(r_peak_times) > 0:
        fig.add_trace(go.Scatter(
            x=r_peak_times, y=filtered[start_idx:end_idx][r_peaks],
            mode='markers', name='R-peaks',
            marker=dict(color='red', size=8, symbol='triangle-up'),
            hovertemplate='R-peak at %{x:.3f}s<extra></extra>',
            showlegend=False
        ), row=2, col=1)

    fig.update_xaxes(title_text="Time (seconds)", row=2, col=1,
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_yaxes(title_text="Amplitude (mV)",
                     gridcolor=COLORS['grid'], zerolinecolor=COLORS['grid'])
    fig.update_layout(
        height=500,
        showlegend=True,
        hovermode='x unified',
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    return fig


# ============================================================
# SPECTROGRAM VIEW (Time-Frequency)
# ============================================================

def plot_spectrogram(
    signal: np.ndarray,
    fs: float,
    title: str = "Spectrogram",
    nperseg: int = 128,
    noverlap: int = 64,
    max_freq: float = 60
) -> go.Figure:
    """
    Create time-frequency spectrogram using scipy.signal.spectrogram.
    """
    from scipy.signal import spectrogram

    f, t, Sxx = spectrogram(signal, fs=fs, nperseg=nperseg, noverlap=noverlap)

    # Limit frequency range
    freq_mask = f <= max_freq
    f = f[freq_mask]
    Sxx = Sxx[freq_mask, :]

    # Convert to dB
    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    fig = go.Figure(data=go.Heatmap(
        x=t,
        y=f,
        z=Sxx_db,
        colorscale='Viridis',
        colorbar=dict(title="Power (dB)"),
        hovertemplate='Time: %{x:.2f}s<br>Freq: %{y:.1f}Hz<br>Power: %{z:.1f}dB<extra></extra>'
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title="Frequency (Hz)",
        height=400,
        margin=dict(l=50, r=20, t=60, b=50),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    return fig