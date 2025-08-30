#!/usr/bin/env python3
"""
Advanced signal analysis examples including chirp signals and spectrograms.
"""

import numpy as np
import matplotlib.pyplot as plt
from haystack_fft import fft, generate_signal, generate_chirp, apply_window
from haystack_fft.utils import magnitude_to_db, generate_noise


def analyze_chirp_signal():
    """Analyze a frequency-swept (chirp) signal."""
    print("Analyzing chirp signal...")
    
    # Generate chirp signal
    start_freq = 50   # Hz
    end_freq = 500    # Hz
    duration = 2.0    # seconds
    sample_rate = 2000
    
    chirp = generate_chirp(start_freq, end_freq, duration, sample_rate, method="linear")
    
    # Create time-frequency analysis (simple spectrogram)
    window_size = 256
    hop_size = 64
    n_windows = (len(chirp) - window_size) // hop_size + 1
    
    spectrogram = np.zeros((window_size // 2, n_windows))
    
    for i in range(n_windows):
        start_idx = i * hop_size
        end_idx = start_idx + window_size
        
        if end_idx <= len(chirp):
            segment = chirp[start_idx:end_idx]
            windowed = apply_window(segment, 'hann')
            spectrum = fft(windowed)
            spectrogram[:, i] = np.abs(spectrum[:window_size//2])
    
    # Convert to dB
    spectrogram_db = magnitude_to_db(spectrogram, reference=np.max(spectrogram))
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Time domain
    t = np.arange(len(chirp)) / sample_rate
    ax1.plot(t, chirp)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'Linear Chirp: {start_freq} Hz → {end_freq} Hz')
    ax1.grid(True)
    
    # Spectrogram
    time_bins = np.arange(n_windows) * hop_size / sample_rate
    freq_bins = np.arange(window_size // 2) * sample_rate / window_size
    
    im = ax2.imshow(spectrogram_db, aspect='auto', origin='lower', 
                    extent=[0, duration, 0, sample_rate//2],
                    vmin=-60, vmax=0, cmap='viridis')
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Frequency (Hz)')
    ax2.set_title('Spectrogram (dB)')
    ax2.set_ylim(0, 600)
    
    # Add theoretical chirp line
    t_theory = np.linspace(0, duration, 100)
    f_theory = start_freq + (end_freq - start_freq) * t_theory / duration
    ax2.plot(t_theory, f_theory, 'r--', linewidth=2, label='Theoretical')
    ax2.legend()
    
    plt.colorbar(im, ax=ax2, label='Magnitude (dB)')
    plt.tight_layout()
    plt.savefig('chirp_analysis.png', dpi=150, bbox_inches='tight')
    print("Chirp analysis saved as 'chirp_analysis.png'")


def analyze_transient_signals():
    """Analyze signals with transient behavior."""
    print("Analyzing transient signals...")
    
    sample_rate = 2000
    duration = 3.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Create a signal with different components appearing at different times
    signal = np.zeros_like(t)
    
    # Tone 1: 0-1s at 200 Hz
    mask1 = (t >= 0) & (t < 1.0)
    signal[mask1] += np.sin(2*np.pi*200*t[mask1])
    
    # Tone 2: 1-2s at 400 Hz
    mask2 = (t >= 1.0) & (t < 2.0)
    signal[mask2] += np.sin(2*np.pi*400*t[mask2])
    
    # Tone 3: 2-3s at 300 Hz
    mask3 = (t >= 2.0) & (t < 3.0)
    signal[mask3] += np.sin(2*np.pi*300*t[mask3])
    
    # Add some noise
    signal += 0.1 * generate_noise(len(signal), 'white', seed=42)
    
    # Apply envelope to make transitions smoother
    fade_length = int(0.05 * sample_rate)  # 50ms fade
    
    # Fade in/out for each segment
    for mask in [mask1, mask2, mask3]:
        indices = np.where(mask)[0]
        if len(indices) > 2 * fade_length:
            # Fade in
            fade_in = np.linspace(0, 1, fade_length)
            signal[indices[:fade_length]] *= fade_in
            
            # Fade out
            fade_out = np.linspace(1, 0, fade_length)
            signal[indices[-fade_length:]] *= fade_out
    
    # Create spectrogram
    window_size = 512
    hop_size = 128
    n_windows = (len(signal) - window_size) // hop_size + 1
    
    spectrogram = np.zeros((window_size // 2, n_windows))
    
    for i in range(n_windows):
        start_idx = i * hop_size
        end_idx = start_idx + window_size
        
        if end_idx <= len(signal):
            segment = signal[start_idx:end_idx]
            windowed = apply_window(segment, 'hann')
            spectrum = fft(windowed)
            spectrogram[:, i] = np.abs(spectrum[:window_size//2])
    
    # Convert to dB
    spectrogram_db = magnitude_to_db(spectrogram, reference=np.max(spectrogram))
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Time domain
    ax1.plot(t, signal)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Transient Signal (200Hz → 400Hz → 300Hz)')
    ax1.grid(True)
    ax1.axvline(x=1.0, color='red', linestyle='--', alpha=0.7, label='Transitions')
    ax1.axvline(x=2.0, color='red', linestyle='--', alpha=0.7)
    ax1.legend()
    
    # Spectrogram
    time_bins = np.arange(n_windows) * hop_size / sample_rate
    freq_bins = np.arange(window_size // 2) * sample_rate / window_size
    
    im = ax2.imshow(spectrogram_db, aspect='auto', origin='lower',
                    extent=[0, duration, 0, sample_rate//2],
                    vmin=-40, vmax=0, cmap='viridis')
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Frequency (Hz)')
    ax2.set_title('Spectrogram showing frequency transitions')
    ax2.set_ylim(0, 800)
    ax2.axvline(x=1.0, color='red', linestyle='--', alpha=0.7)
    ax2.axvline(x=2.0, color='red', linestyle='--', alpha=0.7)
    
    plt.colorbar(im, ax=ax2, label='Magnitude (dB)')
    plt.tight_layout()
    plt.savefig('transient_analysis.png', dpi=150, bbox_inches='tight')
    print("Transient analysis saved as 'transient_analysis.png'")


def compare_fft_sizes():
    """Demonstrate the effect of FFT size on frequency resolution."""
    print("Comparing different FFT sizes...")
    
    # Generate signal with two close frequencies
    sample_rate = 1000
    duration = 1.0
    freq1 = 100    # Hz
    freq2 = 105    # Hz (only 5 Hz apart)
    
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = (np.sin(2*np.pi*freq1*t) + np.sin(2*np.pi*freq2*t))
    
    # Test different FFT sizes
    fft_sizes = [128, 256, 512, 1024]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, fft_size in enumerate(fft_sizes):
        # Take segment and zero-pad to desired FFT size
        segment = signal[:min(fft_size, len(signal))]
        if len(segment) < fft_size:
            padded_signal = np.zeros(fft_size)
            padded_signal[:len(segment)] = segment
            segment = padded_signal
        else:
            segment = segment[:fft_size]
        
        # Apply window
        windowed = apply_window(segment, 'hann')
        
        # Compute FFT
        spectrum = fft(windowed)
        freqs = np.fft.fftfreq(fft_size, 1/sample_rate)
        
        # Plot positive frequencies only
        n_half = fft_size // 2
        freqs_pos = freqs[:n_half]
        magnitude_pos = np.abs(spectrum[:n_half])
        
        freq_resolution = sample_rate / fft_size
        
        axes[i].plot(freqs_pos, magnitude_pos)
        axes[i].set_xlabel('Frequency (Hz)')
        axes[i].set_ylabel('Magnitude')
        axes[i].set_title(f'FFT Size: {fft_size}, Resolution: {freq_resolution:.1f} Hz')
        axes[i].grid(True)
        axes[i].set_xlim(90, 115)
        
        # Mark true frequencies
        axes[i].axvline(x=freq1, color='red', linestyle='--', alpha=0.7, label=f'{freq1} Hz')
        axes[i].axvline(x=freq2, color='green', linestyle='--', alpha=0.7, label=f'{freq2} Hz')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig('fft_resolution_comparison.png', dpi=150, bbox_inches='tight')
    print("FFT resolution comparison saved as 'fft_resolution_comparison.png'")


def main():
    """Main demonstration function."""
    print("=== Advanced Signal Analysis Demonstration ===\n")
    
    analyze_chirp_signal()
    print()
    analyze_transient_signals()
    print()
    compare_fft_sizes()
    
    print(f"\n=== Summary ===")
    print("Generated three plots showing:")
    print("1. chirp_analysis.png - Frequency-swept signal analysis with spectrogram")
    print("2. transient_analysis.png - Analysis of signals with time-varying frequency")
    print("3. fft_resolution_comparison.png - Effect of FFT size on frequency resolution")


if __name__ == "__main__":
    main()