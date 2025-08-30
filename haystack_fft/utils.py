"""
Utility functions for signal generation and preprocessing.
"""

import numpy as np
from typing import Union, Optional, Tuple
from . import windows


def generate_signal(
    frequency: float, 
    duration: float, 
    sample_rate: int = 44100,
    amplitude: float = 1.0,
    phase: float = 0.0,
    signal_type: str = "sine"
) -> np.ndarray:
    """
    Generate a test signal with specified parameters.
    
    Args:
        frequency: Signal frequency in Hz
        duration: Signal duration in seconds
        sample_rate: Sampling rate in Hz
        amplitude: Signal amplitude
        phase: Phase offset in radians
        signal_type: Type of signal ("sine", "cosine", "square", "sawtooth")
        
    Returns:
        Generated signal as numpy array
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    if signal_type == "sine":
        signal = amplitude * np.sin(2 * np.pi * frequency * t + phase)
    elif signal_type == "cosine":
        signal = amplitude * np.cos(2 * np.pi * frequency * t + phase)
    elif signal_type == "square":
        signal = amplitude * np.sign(np.sin(2 * np.pi * frequency * t + phase))
    elif signal_type == "sawtooth":
        signal = amplitude * 2 * (frequency * t - np.floor(frequency * t + 0.5))
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")
    
    return signal


def generate_noise(
    length: int,
    noise_type: str = "white",
    amplitude: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate different types of noise signals.
    
    Args:
        length: Number of samples
        noise_type: Type of noise ("white", "pink")
        amplitude: Noise amplitude
        seed: Random seed for reproducibility
        
    Returns:
        Noise signal
    """
    if seed is not None:
        np.random.seed(seed)
    
    if noise_type == "white":
        return amplitude * np.random.randn(length)
    elif noise_type == "pink":
        # Simple pink noise approximation using filtering
        white = np.random.randn(length)
        # Apply simple low-pass filtering for pink noise approximation
        pink = np.convolve(white, [1, -0.99], mode='same')
        return amplitude * pink / np.std(pink)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")


def generate_chirp(
    start_freq: float,
    end_freq: float,
    duration: float,
    sample_rate: int = 44100,
    method: str = "linear"
) -> np.ndarray:
    """
    Generate a chirp (frequency sweep) signal.
    
    Args:
        start_freq: Starting frequency in Hz
        end_freq: Ending frequency in Hz
        duration: Duration in seconds
        sample_rate: Sampling rate in Hz
        method: Sweep method ("linear", "logarithmic")
        
    Returns:
        Chirp signal
    """
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    if method == "linear":
        # Linear frequency sweep
        freq_t = start_freq + (end_freq - start_freq) * t / duration
        phase = 2 * np.pi * np.cumsum(freq_t) / sample_rate
    elif method == "logarithmic":
        # Logarithmic frequency sweep
        freq_t = start_freq * (end_freq / start_freq) ** (t / duration)
        phase = 2 * np.pi * np.cumsum(freq_t) / sample_rate
    else:
        raise ValueError(f"Unknown sweep method: {method}")
    
    return np.sin(phase)


def apply_window(signal: np.ndarray, window_type: str = "hann") -> np.ndarray:
    """
    Apply a window function to a signal.
    
    Args:
        signal: Input signal
        window_type: Type of window function
        
    Returns:
        Windowed signal
    """
    N = len(signal)
    
    if window_type == "rectangular":
        window = windows.rectangular(N)
    elif window_type == "hann":
        window = windows.hann(N)
    elif window_type == "hamming":
        window = windows.hamming(N)
    elif window_type == "blackman":
        window = windows.blackman(N)
    elif window_type == "bartlett":
        window = windows.bartlett(N)
    else:
        raise ValueError(f"Unknown window type: {window_type}")
    
    return signal * window


def zero_pad(signal: np.ndarray, target_length: int) -> np.ndarray:
    """
    Zero-pad a signal to a target length.
    
    Args:
        signal: Input signal
        target_length: Desired length
        
    Returns:
        Zero-padded signal
    """
    if len(signal) >= target_length:
        return signal[:target_length]
    
    padded = np.zeros(target_length, dtype=signal.dtype)
    padded[:len(signal)] = signal
    return padded


def next_power_of_2(n: int) -> int:
    """
    Find the next power of 2 greater than or equal to n.
    
    Args:
        n: Input number
        
    Returns:
        Next power of 2
    """
    return 1 << (n - 1).bit_length()


def db_to_magnitude(db: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Convert decibels to linear magnitude.
    
    Args:
        db: Value(s) in decibels
        
    Returns:
        Linear magnitude value(s)
    """
    return 10 ** (db / 20)


def magnitude_to_db(
    magnitude: Union[float, np.ndarray], 
    reference: float = 1.0
) -> Union[float, np.ndarray]:
    """
    Convert linear magnitude to decibels.
    
    Args:
        magnitude: Linear magnitude value(s)
        reference: Reference value for dB calculation
        
    Returns:
        Value(s) in decibels
    """
    return 20 * np.log10(np.abs(magnitude) / reference)


def frequency_bins(n_samples: int, sample_rate: int) -> np.ndarray:
    """
    Generate frequency bins for FFT output.
    
    Args:
        n_samples: Number of samples in the signal
        sample_rate: Sampling rate in Hz
        
    Returns:
        Array of frequency values in Hz
    """
    return np.fft.fftfreq(n_samples, 1 / sample_rate)


def find_peaks(
    spectrum: np.ndarray, 
    threshold: Optional[float] = None,
    min_distance: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple peak detection in a spectrum.
    
    Args:
        spectrum: Input spectrum (magnitude)
        threshold: Minimum peak height
        min_distance: Minimum distance between peaks
        
    Returns:
        Tuple of (peak_indices, peak_values)
    """
    if threshold is None:
        threshold = 0.1 * np.max(spectrum)
    
    peaks = []
    values = []
    
    for i in range(1, len(spectrum) - 1):
        if (spectrum[i] > spectrum[i-1] and 
            spectrum[i] > spectrum[i+1] and 
            spectrum[i] > threshold):
            
            # Check minimum distance constraint
            if not peaks or i - peaks[-1] >= min_distance:
                peaks.append(i)
                values.append(spectrum[i])
    
    return np.array(peaks), np.array(values)