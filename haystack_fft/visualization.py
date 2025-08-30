"""
Visualization utilities for spectrograms and time-frequency analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from typing import Optional, Tuple, Union, Dict, Any
from .utils import magnitude_to_db


class SpectrogramPlotter:
    """Class for creating spectrogram visualizations."""
    
    def __init__(self, figsize: Tuple[float, float] = (12, 8)):
        """
        Initialize spectrogram plotter.
        
        Args:
            figsize: Figure size (width, height) in inches
        """
        self.figsize = figsize
        self.default_cmap = 'viridis'
        self.default_db_range = (-80, 0)
    
    def plot_spectrogram(
        self,
        frequencies: np.ndarray,
        times: np.ndarray,
        spectrogram_data: np.ndarray,
        title: str = "Spectrogram",
        xlabel: str = "Time (s)",
        ylabel: str = "Frequency (Hz)",
        db_scale: bool = True,
        db_range: Optional[Tuple[float, float]] = None,
        cmap: str = None,
        interpolation: str = 'nearest',
        ax: Optional[plt.Axes] = None
    ) -> Tuple[plt.Figure, plt.Axes, plt.QuadMesh]:
        """
        Plot a spectrogram.
        
        Args:
            frequencies: Frequency bins
            times: Time bins
            spectrogram_data: Spectrogram matrix [freq x time]
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            db_scale: Convert to dB scale
            db_range: dB range for colormap (min, max)
            cmap: Colormap name
            interpolation: Interpolation method
            ax: Existing axes to plot on
            
        Returns:
            Tuple of (figure, axes, image)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)
        else:
            fig = ax.figure
        
        # Prepare data
        plot_data = spectrogram_data.copy()
        
        if db_scale:
            # Convert to dB
            plot_data = magnitude_to_db(plot_data, reference=np.max(plot_data))
            
            # Apply dB range
            if db_range is None:
                db_range = self.default_db_range
            
            plot_data = np.clip(plot_data, db_range[0], db_range[1])
            colorbar_label = "Magnitude (dB)"
        else:
            colorbar_label = "Magnitude"
        
        # Create mesh plot
        if cmap is None:
            cmap = self.default_cmap
        
        # Create extent for proper axis scaling
        extent = [times[0], times[-1], frequencies[0], frequencies[-1]]
        
        im = ax.imshow(
            plot_data,
            aspect='auto',
            origin='lower',
            extent=extent,
            cmap=cmap,
            interpolation=interpolation,
            vmin=db_range[0] if db_scale else None,
            vmax=db_range[1] if db_scale else None
        )
        
        # Formatting
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(colorbar_label)
        
        return fig, ax, im
    
    def plot_mel_spectrogram(
        self,
        mel_frequencies: np.ndarray,
        times: np.ndarray,
        mel_spectrogram: np.ndarray,
        title: str = "Mel Spectrogram",
        **kwargs
    ) -> Tuple[plt.Figure, plt.Axes, plt.QuadMesh]:
        """
        Plot a mel-scale spectrogram.
        
        Args:
            mel_frequencies: Mel frequency bins
            times: Time bins
            mel_spectrogram: Mel spectrogram matrix
            title: Plot title
            **kwargs: Additional arguments for plot_spectrogram
            
        Returns:
            Tuple of (figure, axes, image)
        """
        kwargs.setdefault('ylabel', 'Mel Frequency')
        return self.plot_spectrogram(
            mel_frequencies, times, mel_spectrogram, title=title, **kwargs
        )
    
    def plot_comparison(
        self,
        spec1_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
        spec2_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
        titles: Tuple[str, str] = ("Spectrogram 1", "Spectrogram 2"),
        **kwargs
    ) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
        """
        Plot two spectrograms side by side for comparison.
        
        Args:
            spec1_data: First spectrogram (frequencies, times, data)
            spec2_data: Second spectrogram (frequencies, times, data)
            titles: Titles for both spectrograms
            **kwargs: Additional arguments for plot_spectrogram
            
        Returns:
            Tuple of (figure, (ax1, ax2))
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(self.figsize[0] * 1.5, self.figsize[1]))
        
        # Plot first spectrogram
        freqs1, times1, data1 = spec1_data
        self.plot_spectrogram(freqs1, times1, data1, title=titles[0], ax=ax1, **kwargs)
        
        # Plot second spectrogram
        freqs2, times2, data2 = spec2_data
        self.plot_spectrogram(freqs2, times2, data2, title=titles[1], ax=ax2, **kwargs)
        
        plt.tight_layout()
        return fig, (ax1, ax2)
    
    def plot_3d_spectrogram(
        self,
        frequencies: np.ndarray,
        times: np.ndarray,
        spectrogram_data: np.ndarray,
        title: str = "3D Spectrogram",
        elevation: float = 30,
        azimuth: float = -60,
        db_scale: bool = True
    ) -> Tuple[plt.Figure, plt.Axes]:
        """
        Create a 3D surface plot of the spectrogram.
        
        Args:
            frequencies: Frequency bins
            times: Time bins
            spectrogram_data: Spectrogram matrix
            title: Plot title
            elevation: Viewing elevation angle
            azimuth: Viewing azimuth angle
            db_scale: Convert to dB scale
            
        Returns:
            Tuple of (figure, axes)
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Create mesh grids
        T, F = np.meshgrid(times, frequencies)
        
        # Prepare data
        Z = spectrogram_data.copy()
        if db_scale:
            Z = magnitude_to_db(Z, reference=np.max(Z))
            Z = np.clip(Z, self.default_db_range[0], self.default_db_range[1])
        
        # Create surface plot
        surf = ax.plot_surface(T, F, Z, cmap=self.default_cmap, alpha=0.8)
        
        # Labels and title
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (Hz)')
        ax.set_zlabel('Magnitude (dB)' if db_scale else 'Magnitude')
        ax.set_title(title)
        
        # Set viewing angle
        ax.view_init(elev=elevation, azim=azimuth)
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
        
        return fig, ax


def plot_stft_phases(
    frequencies: np.ndarray,
    times: np.ndarray,
    stft_matrix: np.ndarray,
    title: str = "STFT Phase",
    unwrap: bool = True,
    figsize: Tuple[float, float] = (12, 8)
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot the phase information from an STFT.
    
    Args:
        frequencies: Frequency bins
        times: Time bins
        stft_matrix: Complex STFT matrix
        title: Plot title
        unwrap: Whether to unwrap phase
        figsize: Figure size
        
    Returns:
        Tuple of (figure, axes)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Extract phase
    phase_data = np.angle(stft_matrix)
    
    if unwrap:
        # Unwrap phase along time axis
        phase_data = np.unwrap(phase_data, axis=1)
    
    # Create plot
    extent = [times[0], times[-1], frequencies[0], frequencies[-1]]
    
    im = ax.imshow(
        phase_data,
        aspect='auto',
        origin='lower',
        extent=extent,
        cmap='hsv',
        vmin=-np.pi,
        vmax=np.pi
    )
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title(title)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Phase (radians)')
    
    return fig, ax


def plot_spectrogram_with_signal(
    signal: np.ndarray,
    frequencies: np.ndarray,
    times: np.ndarray,
    spectrogram_data: np.ndarray,
    sample_rate: float,
    title: str = "Signal and Spectrogram",
    figsize: Tuple[float, float] = (12, 10)
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """
    Plot time-domain signal alongside its spectrogram.
    
    Args:
        signal: Time-domain signal
        frequencies: Frequency bins
        times: Time bins from spectrogram
        spectrogram_data: Spectrogram matrix
        sample_rate: Sampling rate
        title: Overall plot title
        figsize: Figure size
        
    Returns:
        Tuple of (figure, (signal_ax, spectrogram_ax))
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[1, 3])
    
    # Plot time-domain signal
    t_signal = np.arange(len(signal)) / sample_rate
    ax1.plot(t_signal, signal)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Time Domain Signal')
    ax1.grid(True, alpha=0.3)
    
    # Align x-axes
    ax1.set_xlim(times[0], times[-1])
    
    # Plot spectrogram
    plotter = SpectrogramPlotter()
    plotter.plot_spectrogram(frequencies, times, spectrogram_data, 
                           title='Spectrogram', ax=ax2)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig, (ax1, ax2)


def plot_stft_reconstruction(
    original_signal: np.ndarray,
    reconstructed_signal: np.ndarray,
    sample_rate: float,
    title: str = "STFT Reconstruction Comparison",
    figsize: Tuple[float, float] = (12, 8)
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """
    Compare original signal with STFT reconstruction.
    
    Args:
        original_signal: Original time-domain signal
        reconstructed_signal: Reconstructed signal from ISTFT
        sample_rate: Sampling rate
        title: Plot title
        figsize: Figure size
        
    Returns:
        Tuple of (figure, (original_ax, reconstructed_ax, difference_ax))
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize)
    
    # Time axis
    t_orig = np.arange(len(original_signal)) / sample_rate
    t_recon = np.arange(len(reconstructed_signal)) / sample_rate
    
    # Original signal
    ax1.plot(t_orig, original_signal, 'b-', alpha=0.8)
    ax1.set_ylabel('Original')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Original Signal')
    
    # Reconstructed signal
    ax2.plot(t_recon, reconstructed_signal, 'r-', alpha=0.8)
    ax2.set_ylabel('Reconstructed')
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Reconstructed Signal')
    
    # Difference (error)
    min_len = min(len(original_signal), len(reconstructed_signal))
    difference = original_signal[:min_len] - reconstructed_signal[:min_len]
    t_diff = np.arange(min_len) / sample_rate
    
    ax3.plot(t_diff, difference, 'g-', alpha=0.8)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Difference')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Reconstruction Error')
    
    # Calculate and display error metrics
    mse = np.mean(difference ** 2)
    rmse = np.sqrt(mse)
    snr = 10 * np.log10(np.mean(original_signal[:min_len] ** 2) / mse)
    
    ax3.text(0.02, 0.95, f'RMSE: {rmse:.6f}\nSNR: {snr:.2f} dB', 
             transform=ax3.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig, (ax1, ax2, ax3)


def create_spectrogram_animation(
    frequencies: np.ndarray,
    times: np.ndarray,
    spectrogram_data: np.ndarray,
    interval: int = 100,
    figsize: Tuple[float, float] = (10, 8)
) -> Any:
    """
    Create an animated spectrogram showing time progression.
    
    Args:
        frequencies: Frequency bins
        times: Time bins
        spectrogram_data: Spectrogram matrix
        interval: Animation interval in milliseconds
        figsize: Figure size
        
    Returns:
        Animation object
    """
    from matplotlib.animation import FuncAnimation
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, height_ratios=[2, 1])
    
    # Initialize plots
    im = ax1.imshow(
        magnitude_to_db(spectrogram_data),
        aspect='auto',
        origin='lower',
        extent=[times[0], times[-1], frequencies[0], frequencies[-1]],
        cmap='viridis'
    )
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Frequency (Hz)')
    ax1.set_title('Spectrogram')
    
    # Time progression line
    time_line = ax1.axvline(x=times[0], color='red', linewidth=2, alpha=0.8)
    
    # Frequency slice plot
    line, = ax2.plot(frequencies, magnitude_to_db(spectrogram_data[:, 0]))
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Magnitude (dB)')
    ax2.set_title('Frequency Slice at Current Time')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    def animate(frame):
        """Animation function."""
        time_idx = frame % len(times)
        current_time = times[time_idx]
        
        # Update time line
        time_line.set_xdata([current_time, current_time])
        
        # Update frequency slice
        line.set_ydata(magnitude_to_db(spectrogram_data[:, time_idx]))
        
        return time_line, line
    
    anim = FuncAnimation(fig, animate, frames=len(times), 
                        interval=interval, blit=True, repeat=True)
    
    return anim