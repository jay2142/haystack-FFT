"""
Spectrogram analysis module for time-frequency analysis.

This module provides Short-Time Fourier Transform (STFT) functionality
and spectrogram generation for analyzing non-stationary signals.
"""

import numpy as np
from typing import Union, Optional, Tuple, Dict, Any
from .core import fft
from .utils import apply_window, next_power_of_2
from . import windows


class SpectrogramConfig:
    """Configuration class for spectrogram parameters."""
    
    def __init__(
        self,
        window_size: int = 1024,
        hop_size: Optional[int] = None,
        window_type: str = "hann",
        nfft: Optional[int] = None,
        detrend: str = "constant",
        scaling: str = "density"
    ):
        """
        Initialize spectrogram configuration.
        
        Args:
            window_size: Length of each window segment
            hop_size: Number of samples between windows (default: window_size//4)
            window_type: Type of window function
            nfft: Number of FFT points (default: next power of 2 >= window_size)
            detrend: Detrending method ("constant", "linear", "none")
            scaling: Scaling method ("density", "spectrum")
        """
        self.window_size = window_size
        self.hop_size = hop_size or window_size // 4
        self.window_type = window_type
        self.nfft = nfft or next_power_of_2(window_size)
        self.detrend = detrend
        self.scaling = scaling
        
        # Validation
        if self.hop_size <= 0:
            raise ValueError("hop_size must be positive")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.nfft < self.window_size:
            raise ValueError("nfft must be >= window_size")


def stft(
    signal: np.ndarray,
    config: Optional[SpectrogramConfig] = None,
    sample_rate: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Short-Time Fourier Transform of a signal.
    
    Args:
        signal: Input signal
        config: Spectrogram configuration
        sample_rate: Sampling rate in Hz
        
    Returns:
        Tuple of (frequencies, times, stft_matrix)
        frequencies: Frequency bins in Hz
        times: Time bins in seconds
        stft_matrix: Complex STFT coefficients [freq x time]
    """
    if config is None:
        config = SpectrogramConfig()
    
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError("Input signal must be 1-dimensional")
    
    # Calculate number of windows
    n_windows = 1 + (len(signal) - config.window_size) // config.hop_size
    if n_windows <= 0:
        raise ValueError("Signal too short for given window size")
    
    # Generate window function
    if hasattr(windows, config.window_type):
        window = getattr(windows, config.window_type)(config.window_size)
    else:
        raise ValueError(f"Unknown window type: {config.window_type}")
    
    # Initialize STFT matrix
    n_freq_bins = config.nfft // 2 + 1
    stft_matrix = np.zeros((n_freq_bins, n_windows), dtype=complex)
    
    # Compute STFT
    for i in range(n_windows):
        start_idx = i * config.hop_size
        end_idx = start_idx + config.window_size
        
        # Extract and window the segment
        segment = signal[start_idx:end_idx].copy()
        
        # Detrending
        if config.detrend == "constant":
            segment -= np.mean(segment)
        elif config.detrend == "linear":
            segment = _detrend_linear(segment)
        elif config.detrend != "none":
            raise ValueError(f"Unknown detrend method: {config.detrend}")
        
        # Apply window
        windowed_segment = segment * window
        
        # Zero-pad if necessary
        if config.nfft > config.window_size:
            padded_segment = np.zeros(config.nfft)
            padded_segment[:config.window_size] = windowed_segment
            windowed_segment = padded_segment
        
        # Compute FFT
        spectrum = fft(windowed_segment)
        
        # Take only positive frequencies
        stft_matrix[:, i] = spectrum[:n_freq_bins]
    
    # Generate frequency and time axes
    frequencies = np.arange(n_freq_bins) * sample_rate / config.nfft
    times = np.arange(n_windows) * config.hop_size / sample_rate
    
    return frequencies, times, stft_matrix


def spectrogram(
    signal: np.ndarray,
    config: Optional[SpectrogramConfig] = None,
    sample_rate: float = 1.0,
    return_onesided: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute spectrogram (magnitude-squared STFT) of a signal.
    
    Args:
        signal: Input signal
        config: Spectrogram configuration
        sample_rate: Sampling rate in Hz
        return_onesided: Return one-sided spectrogram for real signals
        
    Returns:
        Tuple of (frequencies, times, spectrogram_matrix)
    """
    frequencies, times, stft_matrix = stft(signal, config, sample_rate)
    
    # Compute power spectrogram
    spec_matrix = np.abs(stft_matrix) ** 2
    
    # Apply scaling
    if config and config.scaling == "density":
        # Power spectral density scaling
        if hasattr(windows, config.window_type):
            window = getattr(windows, config.window_type)(config.window_size)
            window_norm = np.sum(window ** 2)
            spec_matrix = spec_matrix / (sample_rate * window_norm)
    
    return frequencies, times, spec_matrix


def istft(
    stft_matrix: np.ndarray,
    config: Optional[SpectrogramConfig] = None,
    sample_rate: float = 1.0,
    length: Optional[int] = None
) -> np.ndarray:
    """
    Inverse Short-Time Fourier Transform.
    
    Reconstructs a time-domain signal from its STFT representation.
    
    Args:
        stft_matrix: STFT coefficients [freq x time]
        config: Spectrogram configuration used for forward transform
        sample_rate: Sampling rate in Hz
        length: Length of output signal (for truncation)
        
    Returns:
        Reconstructed time-domain signal
    """
    if config is None:
        config = SpectrogramConfig()
    
    n_freq_bins, n_windows = stft_matrix.shape
    
    # Reconstruct full FFT spectrum (add negative frequencies)
    if n_freq_bins == config.nfft // 2 + 1:  # One-sided spectrum
        full_spectrum = np.zeros((config.nfft, n_windows), dtype=complex)
        full_spectrum[:n_freq_bins] = stft_matrix
        # Add conjugate symmetric part
        full_spectrum[n_freq_bins:] = np.conj(stft_matrix[-2:0:-1])
    else:
        full_spectrum = stft_matrix
    
    # Generate window
    if hasattr(windows, config.window_type):
        window = getattr(windows, config.window_type)(config.window_size)
    else:
        raise ValueError(f"Unknown window type: {config.window_type}")
    
    # Estimate output length
    if length is None:
        length = (n_windows - 1) * config.hop_size + config.window_size
    
    # Initialize output signal
    signal = np.zeros(length)
    window_sum = np.zeros(length)
    
    # Overlap-add reconstruction
    for i in range(n_windows):
        start_idx = i * config.hop_size
        end_idx = start_idx + config.window_size
        
        if end_idx > length:
            end_idx = length
            actual_window_size = end_idx - start_idx
            if actual_window_size <= 0:
                break
        else:
            actual_window_size = config.window_size
        
        # Inverse FFT
        time_segment = np.fft.ifft(full_spectrum[:, i])
        
        # Take real part and apply window
        real_segment = np.real(time_segment[:actual_window_size])
        windowed_segment = real_segment * window[:actual_window_size]
        
        # Overlap-add
        signal[start_idx:end_idx] += windowed_segment
        window_sum[start_idx:end_idx] += window[:actual_window_size] ** 2
    
    # Normalize by window overlap
    nonzero_mask = window_sum > 1e-10
    signal[nonzero_mask] /= window_sum[nonzero_mask]
    
    return signal


def phase_vocoder(
    stft_matrix: np.ndarray,
    time_stretch_factor: float,
    config: Optional[SpectrogramConfig] = None
) -> np.ndarray:
    """
    Phase vocoder for time-stretching without pitch change.
    
    Args:
        stft_matrix: Input STFT matrix [freq x time]
        time_stretch_factor: Time stretching factor (>1 = slower, <1 = faster)
        config: Spectrogram configuration
        
    Returns:
        Time-stretched STFT matrix
    """
    if config is None:
        config = SpectrogramConfig()
    
    n_freq_bins, n_windows = stft_matrix.shape
    n_output_windows = int(n_windows * time_stretch_factor)
    
    # Output STFT matrix
    output_stft = np.zeros((n_freq_bins, n_output_windows), dtype=complex)
    
    # Phase accumulator
    phase_advance = np.linspace(0, np.pi * config.hop_size / config.window_size, n_freq_bins)
    phase_accumulator = np.angle(stft_matrix[:, 0])
    
    for i in range(n_output_windows):
        # Find corresponding input frame
        input_frame = i / time_stretch_factor
        frame_index = int(input_frame)
        frame_frac = input_frame - frame_index
        
        if frame_index >= n_windows - 1:
            break
        
        # Interpolate magnitude
        if frame_index + 1 < n_windows:
            magnitude = ((1 - frame_frac) * np.abs(stft_matrix[:, frame_index]) +
                        frame_frac * np.abs(stft_matrix[:, frame_index + 1]))
        else:
            magnitude = np.abs(stft_matrix[:, frame_index])
        
        # Update phase
        if frame_index < n_windows:
            target_phase = np.angle(stft_matrix[:, frame_index])
            phase_diff = target_phase - phase_accumulator
            
            # Unwrap phase difference
            phase_diff = np.angle(np.exp(1j * phase_diff))
            
            phase_accumulator += phase_advance + phase_diff
        
        # Construct output frame
        output_stft[:, i] = magnitude * np.exp(1j * phase_accumulator)
    
    return output_stft


def _detrend_linear(x: np.ndarray) -> np.ndarray:
    """Remove linear trend from signal."""
    n = len(x)
    if n < 2:
        return x - np.mean(x)
    
    # Fit linear trend
    t = np.arange(n)
    coeffs = np.polyfit(t, x, 1)
    trend = np.polyval(coeffs, t)
    
    return x - trend


def mel_spectrogram(
    signal: np.ndarray,
    config: Optional[SpectrogramConfig] = None,
    sample_rate: float = 1.0,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute mel-scale spectrogram.
    
    Args:
        signal: Input signal
        config: Spectrogram configuration
        sample_rate: Sampling rate in Hz
        n_mels: Number of mel frequency bins
        fmin: Minimum frequency in Hz
        fmax: Maximum frequency in Hz (default: sample_rate/2)
        
    Returns:
        Tuple of (mel_frequencies, times, mel_spectrogram)
    """
    if fmax is None:
        fmax = sample_rate / 2
    
    # Compute regular spectrogram
    frequencies, times, spec_matrix = spectrogram(signal, config, sample_rate)
    
    # Create mel filter bank
    mel_filters = _create_mel_filterbank(len(frequencies), sample_rate, n_mels, fmin, fmax)
    
    # Apply mel filters
    mel_spec = np.dot(mel_filters, spec_matrix)
    
    # Mel frequency axis
    mel_freqs = _mel_to_hz(_hz_to_mel(fmin) + 
                          np.arange(n_mels) * (_hz_to_mel(fmax) - _hz_to_mel(fmin)) / (n_mels - 1))
    
    return mel_freqs, times, mel_spec


def _hz_to_mel(hz: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert frequency in Hz to mel scale."""
    return 2595 * np.log10(1 + hz / 700)


def _mel_to_hz(mel: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert mel scale to frequency in Hz."""
    return 700 * (10**(mel / 2595) - 1)


def _create_mel_filterbank(
    n_fft: int,
    sample_rate: float,
    n_mels: int,
    fmin: float,
    fmax: float
) -> np.ndarray:
    """Create mel-scale filter bank."""
    # Convert to mel scale
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    
    # Create equally spaced mel points
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    
    # Convert to FFT bin numbers
    bin_points = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    
    # Create filter bank
    filters = np.zeros((n_mels, n_fft // 2 + 1))
    
    for i in range(n_mels):
        left = bin_points[i]
        center = bin_points[i + 1]
        right = bin_points[i + 2]
        
        # Rising edge
        if center > left:
            filters[i, left:center] = (np.arange(left, center) - left) / (center - left)
        
        # Falling edge
        if right > center:
            filters[i, center:right] = (right - np.arange(center, right)) / (right - center)
    
    return filters