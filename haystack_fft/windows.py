"""
Window functions for signal processing.
"""

import numpy as np


def rectangular(N: int) -> np.ndarray:
    """
    Rectangular (uniform) window.
    
    Args:
        N: Window length
        
    Returns:
        Window coefficients
    """
    return np.ones(N)


def hann(N: int) -> np.ndarray:
    """
    Hann window (also known as Hanning window).
    
    Good general-purpose window with moderate spectral leakage.
    
    Args:
        N: Window length
        
    Returns:
        Window coefficients
    """
    n = np.arange(N)
    return 0.5 * (1 - np.cos(2 * np.pi * n / (N - 1)))


def hamming(N: int) -> np.ndarray:
    """
    Hamming window.
    
    Similar to Hann but with different coefficients.
    Better sidelobe suppression than Hann.
    
    Args:
        N: Window length
        
    Returns:
        Window coefficients
    """
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def blackman(N: int) -> np.ndarray:
    """
    Blackman window.
    
    Excellent sidelobe suppression but wider main lobe.
    
    Args:
        N: Window length
        
    Returns:
        Window coefficients
    """
    n = np.arange(N)
    return (0.42 - 0.5 * np.cos(2 * np.pi * n / (N - 1)) + 
            0.08 * np.cos(4 * np.pi * n / (N - 1)))


def bartlett(N: int) -> np.ndarray:
    """
    Bartlett (triangular) window.
    
    Simple triangular window.
    
    Args:
        N: Window length
        
    Returns:
        Window coefficients
    """
    n = np.arange(N)
    return 1 - np.abs((n - (N - 1) / 2) / ((N - 1) / 2))


def kaiser(N: int, beta: float = 8.6) -> np.ndarray:
    """
    Kaiser window.
    
    Flexible window with adjustable trade-off between
    main lobe width and sidelobe level.
    
    Args:
        N: Window length
        beta: Shape parameter (higher = better sidelobe suppression)
        
    Returns:
        Window coefficients
    """
    n = np.arange(N)
    alpha = (N - 1) / 2
    
    # Modified Bessel function of the first kind (approximation)
    def i0(x):
        """Approximation of modified Bessel function I0."""
        return np.sum([(x/2)**(2*k) / (np.math.factorial(k))**2 
                      for k in range(10)], axis=0)
    
    return i0(beta * np.sqrt(1 - ((n - alpha) / alpha) ** 2)) / i0(beta)


def tukey(N: int, alpha: float = 0.5) -> np.ndarray:
    """
    Tukey window (tapered cosine).
    
    Combination of rectangular and cosine windows.
    
    Args:
        N: Window length
        alpha: Fraction of the window inside the cosine tapered region
        
    Returns:
        Window coefficients
    """
    if alpha <= 0:
        return rectangular(N)
    elif alpha >= 1:
        return hann(N)
    
    n = np.arange(N)
    window = np.ones(N)
    
    # Length of taper region on each side
    taper_len = int(alpha * N / 2)
    
    # Left taper
    left_taper = 0.5 * (1 + np.cos(np.pi * (2 * n[:taper_len] / (alpha * N) - 1)))
    window[:taper_len] = left_taper
    
    # Right taper
    right_start = N - taper_len
    right_taper = 0.5 * (1 + np.cos(np.pi * (2 * (n[right_start:] - right_start) / (alpha * N) + 1)))
    window[right_start:] = right_taper
    
    return window


def get_window_gain(window: np.ndarray) -> float:
    """
    Calculate the coherent gain of a window function.
    
    The coherent gain accounts for the amplitude reduction
    caused by windowing.
    
    Args:
        window: Window coefficients
        
    Returns:
        Coherent gain factor
    """
    return len(window) / np.sum(window)


def get_window_noise_gain(window: np.ndarray) -> float:
    """
    Calculate the noise gain of a window function.
    
    The noise gain accounts for the noise bandwidth
    increase caused by windowing.
    
    Args:
        window: Window coefficients
        
    Returns:
        Noise gain factor
    """
    return len(window) * np.sum(window ** 2) / (np.sum(window) ** 2)