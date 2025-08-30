"""
Core FFT implementation module containing DFT and FFT algorithms.
"""

import numpy as np
from typing import Union, List


def dft(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the Discrete Fourier Transform using the naive O(N²) algorithm.
    
    This is the straightforward implementation for educational purposes.
    For large arrays, use fft() instead.
    
    Args:
        x: Input signal (real or complex)
        
    Returns:
        Complex-valued frequency domain representation
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    k = n.reshape((N, 1))
    
    # Compute the DFT matrix
    W = np.exp(-2j * np.pi * k * n / N)
    
    return np.dot(W, x)


def idft(X: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the Inverse Discrete Fourier Transform.
    
    Args:
        X: Frequency domain representation
        
    Returns:
        Time domain signal
    """
    X = np.asarray(X, dtype=complex)
    N = len(X)
    n = np.arange(N)
    k = n.reshape((N, 1))
    
    # Compute the inverse DFT matrix
    W = np.exp(2j * np.pi * k * n / N)
    
    return np.dot(W, X) / N


def _fft_recursive(x: np.ndarray) -> np.ndarray:
    """
    Recursive implementation of the Cooley-Tukey FFT algorithm.
    
    This is a divide-and-conquer algorithm that reduces complexity
    from O(N²) to O(N log N).
    """
    N = len(x)
    
    # Base case
    if N <= 1:
        return x
    
    # Ensure N is a power of 2
    if N % 2 != 0:
        raise ValueError("Array length must be a power of 2 for this FFT implementation")
    
    # Divide
    even = _fft_recursive(x[0::2])
    odd = _fft_recursive(x[1::2])
    
    # Conquer
    T = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    
    return np.concatenate([even + T, even - T])


def fft(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the Fast Fourier Transform using the Cooley-Tukey algorithm.
    
    This implementation requires the input length to be a power of 2.
    For other lengths, the input is zero-padded.
    
    Args:
        x: Input signal (real or complex)
        
    Returns:
        Complex-valued frequency domain representation
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    
    # Find next power of 2
    N_padded = 1
    while N_padded < N:
        N_padded *= 2
    
    # Zero-pad if necessary
    if N_padded > N:
        x_padded = np.zeros(N_padded, dtype=complex)
        x_padded[:N] = x
        x = x_padded
    
    return _fft_recursive(x)


def ifft(X: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the Inverse Fast Fourier Transform.
    
    Args:
        X: Frequency domain representation
        
    Returns:
        Time domain signal
    """
    X = np.asarray(X, dtype=complex)
    
    # Use the property that IFFT(X) = conj(FFT(conj(X))) / N
    X_conj = np.conj(X)
    result = _fft_recursive(X_conj)
    result = np.conj(result) / len(result)
    
    return result


def rfft(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Real-input FFT that returns only positive frequencies.
    
    For real inputs, the negative frequencies are redundant,
    so this function returns only the first half of the spectrum.
    
    Args:
        x: Real-valued input signal
        
    Returns:
        One-sided frequency spectrum
    """
    x = np.asarray(x, dtype=float)
    spectrum = fft(x)
    
    # Return only positive frequencies
    N = len(spectrum)
    return spectrum[:N//2 + 1]


def power_spectrum(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the power spectrum (magnitude squared) of a signal.
    
    Args:
        x: Input signal
        
    Returns:
        Power spectrum
    """
    spectrum = fft(x)
    return np.abs(spectrum) ** 2


def magnitude_spectrum(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the magnitude spectrum of a signal.
    
    Args:
        x: Input signal
        
    Returns:
        Magnitude spectrum
    """
    spectrum = fft(x)
    return np.abs(spectrum)


def phase_spectrum(x: Union[List, np.ndarray]) -> np.ndarray:
    """
    Compute the phase spectrum of a signal.
    
    Args:
        x: Input signal
        
    Returns:
        Phase spectrum in radians
    """
    spectrum = fft(x)
    return np.angle(spectrum)