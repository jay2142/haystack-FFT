#!/usr/bin/env python3
"""
Basic FFT demonstration showing the difference between DFT and FFT performance.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from haystack_fft import fft, dft, generate_signal


def compare_algorithms():
    """Compare DFT vs FFT performance and accuracy."""
    print("Comparing DFT vs FFT algorithms...")
    
    # Generate test signal
    sample_rate = 1000
    duration = 1.0
    frequencies = [50, 120, 200]  # Hz
    
    signal = np.zeros(int(sample_rate * duration))
    for freq in frequencies:
        signal += generate_signal(freq, duration, sample_rate, amplitude=1/len(frequencies))
    
    # Add some noise
    signal += 0.1 * np.random.randn(len(signal))
    
    print(f"Signal length: {len(signal)} samples")
    
    # Time DFT
    start_time = time.time()
    dft_result = dft(signal[:128])  # Use smaller size for DFT due to O(N²) complexity
    dft_time = time.time() - start_time
    
    # Time FFT
    start_time = time.time()
    fft_result = fft(signal)
    fft_time = time.time() - start_time
    
    print(f"DFT time (128 samples): {dft_time:.4f} seconds")
    print(f"FFT time ({len(signal)} samples): {fft_time:.4f} seconds")
    
    # Verify accuracy on smaller signal
    small_signal = signal[:128]
    dft_small = dft(small_signal)
    fft_small = fft(small_signal)[:128]  # Truncate to original size
    
    error = np.mean(np.abs(dft_small - fft_small))
    print(f"Mean absolute error between DFT and FFT: {error:.2e}")
    
    return signal, fft_result


def plot_spectrum(signal, spectrum, sample_rate):
    """Plot time domain signal and frequency spectrum."""
    # Time axis
    t = np.arange(len(signal)) / sample_rate
    
    # Frequency axis
    freqs = np.fft.fftfreq(len(spectrum), 1/sample_rate)
    
    # Only plot positive frequencies
    n_half = len(spectrum) // 2
    freqs_pos = freqs[:n_half]
    spectrum_pos = spectrum[:n_half]
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Time domain
    ax1.plot(t, signal)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Time Domain Signal')
    ax1.grid(True)
    
    # Frequency domain
    ax2.plot(freqs_pos, np.abs(spectrum_pos))
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Magnitude')
    ax2.set_title('Frequency Spectrum')
    ax2.grid(True)
    ax2.set_xlim(0, 500)  # Focus on lower frequencies
    
    plt.tight_layout()
    plt.savefig('fft_demo.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'fft_demo.png'")


def main():
    """Main demonstration function."""
    print("=== Basic FFT Demonstration ===\n")
    
    # Compare algorithms
    signal, spectrum = compare_algorithms()
    
    print("\n=== Generating plots ===")
    plot_spectrum(signal, spectrum, 1000)
    
    print("\n=== Peak Detection ===")
    from haystack_fft.utils import find_peaks, frequency_bins
    
    # Find peaks in the spectrum
    magnitude = np.abs(spectrum)
    freqs = frequency_bins(len(spectrum), 1000)
    
    peaks, peak_values = find_peaks(magnitude[:len(magnitude)//2])
    
    print("Detected frequency peaks:")
    for i, (peak_idx, peak_val) in enumerate(zip(peaks, peak_values)):
        freq = freqs[peak_idx]
        print(f"  Peak {i+1}: {freq:.1f} Hz (magnitude: {peak_val:.3f})")


if __name__ == "__main__":
    main()