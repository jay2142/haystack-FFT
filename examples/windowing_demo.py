#!/usr/bin/env python3
"""
Demonstration of different window functions and their effects on FFT analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from haystack_fft import fft, generate_signal, apply_window
from haystack_fft import windows


def demonstrate_spectral_leakage():
    """Show how windowing reduces spectral leakage."""
    print("Demonstrating spectral leakage and windowing effects...")
    
    # Generate a signal that doesn't fit exactly in the window
    sample_rate = 1000
    duration = 1.0
    frequency = 50.5  # Non-integer multiple of fundamental frequency
    
    signal = generate_signal(frequency, duration, sample_rate)
    
    # Apply different windows
    window_types = ['rectangular', 'hann', 'hamming', 'blackman']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, window_type in enumerate(window_types):
        windowed_signal = apply_window(signal, window_type)
        spectrum = fft(windowed_signal)
        
        freqs = np.fft.fftfreq(len(spectrum), 1/sample_rate)
        magnitude = np.abs(spectrum)
        
        # Plot only positive frequencies
        n_half = len(spectrum) // 2
        freqs_pos = freqs[:n_half]
        magnitude_pos = magnitude[:n_half]
        
        axes[i].semilogy(freqs_pos, magnitude_pos)
        axes[i].set_xlabel('Frequency (Hz)')
        axes[i].set_ylabel('Magnitude (log scale)')
        axes[i].set_title(f'{window_type.capitalize()} Window')
        axes[i].grid(True)
        axes[i].set_xlim(0, 200)
        axes[i].axvline(x=frequency, color='red', linestyle='--', 
                       label=f'True frequency ({frequency} Hz)')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig('windowing_demo.png', dpi=150, bbox_inches='tight')
    print("Windowing comparison saved as 'windowing_demo.png'")


def compare_window_properties():
    """Compare different window function properties."""
    print("\nComparing window function properties...")
    
    N = 256
    window_funcs = {
        'Rectangular': windows.rectangular,
        'Hann': windows.hann,
        'Hamming': windows.hamming,
        'Blackman': windows.blackman,
        'Bartlett': windows.bartlett,
        'Tukey (α=0.5)': lambda n: windows.tukey(n, 0.5),
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    print("Window properties:")
    print(f"{'Window':<15} {'Coherent Gain':<15} {'Noise Gain':<15}")
    print("-" * 45)
    
    for name, func in window_funcs.items():
        window = func(N)
        
        # Calculate gains
        coherent_gain = windows.get_window_gain(window)
        noise_gain = windows.get_window_noise_gain(window)
        
        print(f"{name:<15} {coherent_gain:<15.3f} {noise_gain:<15.3f}")
        
        # Plot time domain
        ax1.plot(window, label=name)
        
        # Plot frequency domain (window's frequency response)
        window_spectrum = np.abs(fft(np.concatenate([window, np.zeros(N*3)])))
        freqs = np.arange(len(window_spectrum)) / len(window_spectrum)
        
        # Normalize and convert to dB
        window_spectrum_db = 20 * np.log10(window_spectrum / np.max(window_spectrum))
        
        ax2.plot(freqs[:len(freqs)//8], window_spectrum_db[:len(freqs)//8], label=name)
    
    ax1.set_xlabel('Sample')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Window Functions (Time Domain)')
    ax1.legend()
    ax1.grid(True)
    
    ax2.set_xlabel('Normalized Frequency')
    ax2.set_ylabel('Magnitude (dB)')
    ax2.set_title('Window Functions (Frequency Response)')
    ax2.set_ylim(-80, 5)
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('window_comparison.png', dpi=150, bbox_inches='tight')
    print("Window comparison saved as 'window_comparison.png'")


def analyze_noisy_signal():
    """Demonstrate windowing on a noisy signal."""
    print("\nAnalyzing noisy signal with different windows...")
    
    # Create a signal with multiple frequency components and noise
    sample_rate = 2000
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Signal components
    signal = (np.sin(2*np.pi*100*t) +           # 100 Hz
              0.5*np.sin(2*np.pi*200*t) +       # 200 Hz
              0.3*np.sin(2*np.pi*350*t))        # 350 Hz
    
    # Add noise
    noise_level = 0.2
    noisy_signal = signal + noise_level * np.random.randn(len(signal))
    
    # Analyze with different windows
    segment_length = 512
    windows_to_test = ['rectangular', 'hann', 'blackman']
    
    fig, axes = plt.subplots(len(windows_to_test), 2, figsize=(15, 12))
    
    for i, window_type in enumerate(windows_to_test):
        # Take a segment and apply window
        segment = noisy_signal[:segment_length]
        windowed_segment = apply_window(segment, window_type)
        
        # Compute spectrum
        spectrum = fft(windowed_segment)
        freqs = np.fft.fftfreq(len(spectrum), 1/sample_rate)
        
        # Plot time domain
        axes[i, 0].plot(segment, alpha=0.7, label='Original')
        axes[i, 0].plot(windowed_segment, label='Windowed')
        axes[i, 0].set_title(f'{window_type.capitalize()} Window - Time Domain')
        axes[i, 0].set_xlabel('Sample')
        axes[i, 0].set_ylabel('Amplitude')
        axes[i, 0].legend()
        axes[i, 0].grid(True)
        
        # Plot frequency domain
        n_half = len(spectrum) // 2
        freqs_pos = freqs[:n_half]
        magnitude_pos = np.abs(spectrum[:n_half])
        
        axes[i, 1].plot(freqs_pos, magnitude_pos)
        axes[i, 1].set_title(f'{window_type.capitalize()} Window - Frequency Domain')
        axes[i, 1].set_xlabel('Frequency (Hz)')
        axes[i, 1].set_ylabel('Magnitude')
        axes[i, 1].grid(True)
        axes[i, 1].set_xlim(0, 500)
        
        # Mark true frequencies
        for freq in [100, 200, 350]:
            axes[i, 1].axvline(x=freq, color='red', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('noisy_signal_analysis.png', dpi=150, bbox_inches='tight')
    print("Noisy signal analysis saved as 'noisy_signal_analysis.png'")


def main():
    """Main demonstration function."""
    print("=== Windowing Effects Demonstration ===\n")
    
    demonstrate_spectral_leakage()
    compare_window_properties()
    analyze_noisy_signal()
    
    print(f"\n=== Summary ===")
    print("Generated three plots showing:")
    print("1. windowing_demo.png - Effects of different windows on spectral leakage")
    print("2. window_comparison.png - Window properties and frequency responses")
    print("3. noisy_signal_analysis.png - Windowing effects on noisy signals")


if __name__ == "__main__":
    main()