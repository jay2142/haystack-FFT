"""
Haystack FFT - A lightweight Fast Fourier Transform library
"""

from .core import fft, ifft, dft, idft
from .utils import generate_signal, apply_window
from . import windows
from .spectrogram import (
    stft, istft, spectrogram, SpectrogramConfig, 
    phase_vocoder, mel_spectrogram
)
from .visualization import SpectrogramPlotter

__version__ = "0.1.0"
__all__ = [
    "fft", "ifft", "dft", "idft", 
    "generate_signal", "apply_window", "windows",
    "stft", "istft", "spectrogram", "SpectrogramConfig",
    "phase_vocoder", "mel_spectrogram", "SpectrogramPlotter"
]