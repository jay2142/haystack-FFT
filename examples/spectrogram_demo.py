#!/usr/bin/env python3
"""
Comprehensive spectrogram analysis demonstration.

This script showcases the new spectrogram functionality including:
- Short-Time Fourier Transform (STFT)
- Spectrogram generation and visualization
- Mel-scale spectrograms
- Phase vocoder time-stretching
- STFT reconstruction
"""

import numpy as np
import matplotlib.pyplot as plt
from haystack_fft import (
    generate_signal, generate_chirp, generate_noise,
    stft, istft, spectrogram, SpectrogramConfig,
    SpectrogramPlotter, mel_spectrogram, phase_vocoder
)
from haystack_fft.visualization import (
    plot_stft_phases, plot_spectrogram_with_signal,
    plot_stft_reconstruction
)


def basic_spectrogram_demo():
    """Demonstrate basic spectrogram functionality."""
    print("=== Basic Spectrogram Demo ===")
    
    # Create a test signal with multiple frequency components
    sample_rate = 4000
    duration = 3.0
    
    # Generate complex signal
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Multiple tones that change over time
    signal = np.zeros_like(t)
    
    # First second: 300 Hz
    mask1 = t < 1.0
    signal[mask1] = generate_signal(300, 1.0, sample_rate)[:np.sum(mask1)]
    
    # Second second: 300 Hz + 600 Hz
    mask2 = (t >= 1.0) & (t < 2.0)
    if np.sum(mask2) > 0:
        sig1 = generate_signal(300, 1.0, sample_rate)[:np.sum(mask2)]
        sig2 = generate_signal(600, 1.0, sample_rate)[:np.sum(mask2)]
        signal[mask2] = 0.7 * sig1 + 0.5 * sig2
    
    # Third second: chirp from 200 to 800 Hz
    mask3 = t >= 2.0
    if np.sum(mask3) > 0:
        chirp_duration = np.sum(mask3) / sample_rate
        chirp_sig = generate_chirp(200, 800, chirp_duration, sample_rate)
        signal[mask3] = 0.8 * chirp_sig[:np.sum(mask3)]
    
    # Add some noise
    noise = generate_noise(len(signal), "white", amplitude=0.1, seed=42)
    signal += noise
    
    # Configure spectrogram parameters
    config = SpectrogramConfig(
        window_size=512,
        hop_size=128,
        window_type="hann",
        nfft=1024
    )
    
    # Compute spectrogram
    frequencies, times, spec_data = spectrogram(signal, config, sample_rate)
    
    print(f"Signal length: {len(signal)} samples ({duration:.1f} seconds)")
    print(f"Spectrogram shape: {spec_data.shape}")
    print(f"Frequency resolution: {frequencies[1] - frequencies[0]:.1f} Hz")
    print(f"Time resolution: {times[1] - times[0]:.3f} seconds")
    
    # Create visualization
    plotter = SpectrogramPlotter(figsize=(14, 8))
    
    # Plot signal with spectrogram
    fig, (ax1, ax2) = plot_spectrogram_with_signal(
        signal, frequencies, times, spec_data, sample_rate,
        title="Multi-Component Signal Analysis"
    )
    
    plt.savefig('basic_spectrogram_demo.png', dpi=150, bbox_inches='tight')
    print("Saved: basic_spectrogram_demo.png")
    
    return signal, frequencies, times, spec_data, config


def window_comparison_demo():
    """Compare different windowing effects on spectrograms."""
    print("\n=== Window Comparison Demo ===")
    
    # Create test signal with spectral leakage
    sample_rate = 2000
    duration = 2.0
    frequency = 150.5  # Non-integer bin frequency
    
    signal = generate_signal(frequency, duration, sample_rate)
    
    # Test different windows
    window_types = ['rectangular', 'hann', 'hamming', 'blackman']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()
    
    plotter = SpectrogramPlotter()
    
    for i, window_type in enumerate(window_types):
        config = SpectrogramConfig(
            window_size=256,
            hop_size=64,
            window_type=window_type
        )
        
        frequencies, times, spec_data = spectrogram(signal, config, sample_rate)
        
        plotter.plot_spectrogram(
            frequencies, times, spec_data,
            title=f'{window_type.capitalize()} Window',
            ax=axes[i]
        )
        
        # Mark the true frequency
        axes[i].axhline(y=frequency, color='red', linestyle='--', 
                       alpha=0.7, label=f'{frequency} Hz')
        axes[i].legend()
        axes[i].set_ylim(0, 500)
    
    plt.tight_layout()
    plt.savefig('window_comparison_spectrograms.png', dpi=150, bbox_inches='tight')
    print("Saved: window_comparison_spectrograms.png")


def stft_reconstruction_demo():
    """Demonstrate STFT reconstruction quality."""
    print("\n=== STFT Reconstruction Demo ===")
    
    # Create test signal
    sample_rate = 8000
    duration = 1.5
    
    # Mix of different frequency components
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = (0.5 * generate_signal(440, duration, sample_rate) +
             0.3 * generate_signal(880, duration, sample_rate) +
             0.2 * generate_signal(1320, duration, sample_rate))
    
    # Add some noise
    signal += 0.05 * generate_noise(len(signal), "white", seed=123)
    
    # Configure STFT
    config = SpectrogramConfig(
        window_size=1024,
        hop_size=256,
        window_type="hann"
    )
    
    # Forward STFT
    frequencies, times, stft_matrix = stft(signal, config, sample_rate)
    
    # Reconstruct signal
    reconstructed = istft(stft_matrix, config, sample_rate, length=len(signal))
    
    # Plot comparison
    fig, axes = plot_stft_reconstruction(
        signal, reconstructed, sample_rate,
        title="STFT Perfect Reconstruction Test"
    )
    
    plt.savefig('stft_reconstruction_demo.png', dpi=150, bbox_inches='tight')
    print("Saved: stft_reconstruction_demo.png")
    
    # Calculate reconstruction quality metrics
    min_len = min(len(signal), len(reconstructed))
    mse = np.mean((signal[:min_len] - reconstructed[:min_len]) ** 2)
    rmse = np.sqrt(mse)
    snr = 10 * np.log10(np.mean(signal[:min_len] ** 2) / mse)
    
    print(f"Reconstruction quality:")
    print(f"  RMSE: {rmse:.8f}")
    print(f"  SNR: {snr:.2f} dB")
    
    return signal, reconstructed, stft_matrix, config


def phase_vocoder_demo():
    """Demonstrate phase vocoder time-stretching."""
    print("\n=== Phase Vocoder Demo ===")
    
    # Create test signal - a simple melody
    sample_rate = 8000
    duration = 2.0
    
    # Create a "melody" with different frequencies
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = np.zeros_like(t)
    
    # Divide into segments with different frequencies
    n_segments = 4
    segment_length = len(signal) // n_segments
    frequencies = [261.63, 293.66, 329.63, 349.23]  # C, D, E, F
    
    for i, freq in enumerate(frequencies):
        start_idx = i * segment_length
        end_idx = start_idx + segment_length
        if end_idx > len(signal):
            end_idx = len(signal)
        
        segment_t = t[start_idx:end_idx]
        signal[start_idx:end_idx] = np.sin(2 * np.pi * freq * segment_t)
    
    # Apply envelope
    envelope = np.exp(-0.5 * np.abs(t - duration/2))
    signal *= envelope
    
    # Configure STFT
    config = SpectrogramConfig(
        window_size=1024,
        hop_size=256,
        window_type="hann"
    )
    
    # Compute STFT
    frequencies_bins, times, stft_matrix = stft(signal, config, sample_rate)
    
    # Apply phase vocoder with different stretch factors
    stretch_factors = [0.5, 1.0, 1.5, 2.0]  # 0.5 = faster, 2.0 = slower
    
    fig, axes = plt.subplots(len(stretch_factors), 1, figsize=(15, 12))
    plotter = SpectrogramPlotter()
    
    for i, factor in enumerate(stretch_factors):
        if factor == 1.0:
            # Original
            stretched_stft = stft_matrix
            title = f"Original (1.0x speed)"
        else:
            # Time-stretched
            stretched_stft = phase_vocoder(stft_matrix, factor, config)
            title = f"Time-stretched ({factor}x duration, {1/factor:.1f}x speed)"
        
        # Reconstruct signal
        stretched_signal = istft(stretched_stft, config, sample_rate)
        
        # Compute spectrogram for visualization
        _, stretched_times, stretched_spec = spectrogram(
            stretched_signal, config, sample_rate
        )
        
        plotter.plot_spectrogram(
            frequencies_bins, stretched_times, stretched_spec,
            title=title, ax=axes[i]
        )
        axes[i].set_ylim(0, 1000)
    
    plt.tight_layout()
    plt.savefig('phase_vocoder_demo.png', dpi=150, bbox_inches='tight')
    print("Saved: phase_vocoder_demo.png")


def mel_spectrogram_demo():
    """Demonstrate mel-scale spectrograms."""
    print("\n=== Mel Spectrogram Demo ===")
    
    # Create a signal with rich harmonic content
    sample_rate = 16000
    duration = 3.0
    
    # Fundamental frequency that changes over time
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Create a signal with harmonics
    fundamental_freq = 150 + 50 * np.sin(2 * np.pi * 0.5 * t)  # Vibrato
    signal = np.zeros_like(t)
    
    # Add harmonics
    harmonics = [1, 2, 3, 4, 5]
    amplitudes = [1.0, 0.5, 0.3, 0.2, 0.1]
    
    for harmonic, amplitude in zip(harmonics, amplitudes):
        phase = 2 * np.pi * harmonic * np.cumsum(fundamental_freq) / sample_rate
        signal += amplitude * np.sin(phase)
    
    # Add some noise
    signal += 0.1 * generate_noise(len(signal), "white", seed=456)
    
    # Configure spectrogram
    config = SpectrogramConfig(
        window_size=2048,
        hop_size=512,
        window_type="hann"
    )
    
    # Compute regular and mel spectrograms
    frequencies, times, regular_spec = spectrogram(signal, config, sample_rate)
    mel_frequencies, mel_times, mel_spec = mel_spectrogram(
        signal, config, sample_rate, n_mels=80, fmin=50, fmax=8000
    )
    
    # Create comparison plot
    plotter = SpectrogramPlotter(figsize=(16, 10))
    
    spec_data = [(frequencies, times, regular_spec), 
                 (mel_frequencies, mel_times, mel_spec)]
    titles = ("Linear Frequency Spectrogram", "Mel-Scale Spectrogram")
    
    fig, (ax1, ax2) = plotter.plot_comparison(
        spec_data[0], spec_data[1], titles=titles
    )
    
    # Adjust y-limits for better visualization
    ax1.set_ylim(0, 2000)
    
    plt.savefig('mel_spectrogram_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: mel_spectrogram_comparison.png")
    
    print(f"Regular spectrogram shape: {regular_spec.shape}")
    print(f"Mel spectrogram shape: {mel_spec.shape}")
    print(f"Frequency range: {frequencies[0]:.1f} - {frequencies[-1]:.1f} Hz")
    print(f"Mel frequency range: {mel_frequencies[0]:.1f} - {mel_frequencies[-1]:.1f} Hz")


def advanced_analysis_demo():
    """Demonstrate advanced spectrogram analysis techniques."""
    print("\n=== Advanced Analysis Demo ===")
    
    # Create a complex signal with time-varying characteristics
    sample_rate = 4000
    duration = 4.0
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # Build a complex signal
    signal = np.zeros_like(t)
    
    # Segment 1: Steady tones (0-1s)
    mask1 = t < 1.0
    signal[mask1] += (0.6 * np.sin(2*np.pi*400*t[mask1]) + 
                     0.4 * np.sin(2*np.pi*600*t[mask1]))
    
    # Segment 2: Frequency modulation (1-2s)
    mask2 = (t >= 1.0) & (t < 2.0)
    carrier_freq = 500
    mod_freq = 10
    mod_depth = 100
    instantaneous_freq = carrier_freq + mod_depth * np.sin(2*np.pi*mod_freq*t[mask2])
    phase = 2*np.pi * np.cumsum(instantaneous_freq) / sample_rate
    signal[mask2] = 0.7 * np.sin(phase)
    
    # Segment 3: Amplitude modulation (2-3s)
    mask3 = (t >= 2.0) & (t < 3.0)
    carrier = np.sin(2*np.pi*450*t[mask3])
    modulator = 0.5 * (1 + np.sin(2*np.pi*5*t[mask3]))
    signal[mask3] = 0.8 * carrier * modulator
    
    # Segment 4: Chirp with harmonics (3-4s)
    mask4 = t >= 3.0
    chirp_duration = np.sum(mask4) / sample_rate
    base_chirp = generate_chirp(200, 1000, chirp_duration, sample_rate)[:np.sum(mask4)]
    # Add second harmonic
    harmonic_chirp = generate_chirp(400, 2000, chirp_duration, sample_rate)[:np.sum(mask4)]
    signal[mask4] = 0.6 * base_chirp + 0.3 * harmonic_chirp
    
    # Add background noise
    signal += 0.08 * generate_noise(len(signal), "white", seed=789)
    
    # High-resolution spectrogram configuration
    config = SpectrogramConfig(
        window_size=1024,
        hop_size=128,
        window_type="blackman"  # Good sidelobe suppression
    )
    
    # Compute STFT for phase analysis
    frequencies, times, stft_matrix = stft(signal, config, sample_rate)
    _, _, spec_data = spectrogram(signal, config, sample_rate)
    
    # Create comprehensive analysis figure
    fig = plt.figure(figsize=(16, 12))
    
    # Time-domain signal
    ax1 = plt.subplot(3, 2, (1, 2))
    ax1.plot(t, signal)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title('Complex Test Signal')
    ax1.grid(True, alpha=0.3)
    
    # Add segment markers
    for seg_time in [1.0, 2.0, 3.0]:
        ax1.axvline(x=seg_time, color='red', linestyle='--', alpha=0.7)
    
    # Spectrogram
    ax2 = plt.subplot(3, 2, (3, 4))
    plotter = SpectrogramPlotter()
    plotter.plot_spectrogram(frequencies, times, spec_data, ax=ax2)
    ax2.set_ylim(0, 1500)
    
    # Phase plot
    ax3 = plt.subplot(3, 2, 5)
    plot_stft_phases(frequencies, times, stft_matrix, 
                    title="STFT Phase (Unwrapped)", ax=ax3)
    ax3.set_ylim(0, 1500)
    
    # Instantaneous frequency (simplified)
    ax4 = plt.subplot(3, 2, 6)
    
    # Compute instantaneous frequency from phase
    phase_data = np.angle(stft_matrix)
    unwrapped_phase = np.unwrap(phase_data, axis=1)
    inst_freq = np.diff(unwrapped_phase, axis=1) * sample_rate / (2 * np.pi * config.hop_size)
    
    # Average over frequency bins weighted by magnitude
    weights = np.abs(stft_matrix[:, :-1])
    weighted_freq = np.sum(inst_freq * weights * frequencies[:, np.newaxis], axis=0)
    weighted_freq /= np.sum(weights, axis=0)
    
    ax4.plot(times[:-1], weighted_freq)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Weighted Freq (Hz)')
    ax4.set_title('Instantaneous Frequency')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1000)
    
    plt.tight_layout()
    plt.savefig('advanced_spectrogram_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved: advanced_spectrogram_analysis.png")
    
    # Print analysis summary
    print("Signal characteristics by segment:")
    print("  0-1s: Steady two-tone (400 + 600 Hz)")
    print("  1-2s: Frequency modulation (500 ± 100 Hz @ 10 Hz)")
    print("  2-3s: Amplitude modulation (450 Hz carrier @ 5 Hz)")
    print("  3-4s: Linear chirp with harmonics (200-1000 Hz)")


def main():
    """Run all spectrogram demonstrations."""
    print("=== Spectrogram Analysis Demonstration Suite ===\n")
    
    try:
        # Run all demos
        basic_spectrogram_demo()
        window_comparison_demo()
        stft_reconstruction_demo()
        phase_vocoder_demo()
        mel_spectrogram_demo()
        advanced_analysis_demo()
        
        print(f"\n=== Demo Complete ===")
        print("Generated files:")
        print("  1. basic_spectrogram_demo.png - Multi-component signal analysis")
        print("  2. window_comparison_spectrograms.png - Window function effects")
        print("  3. stft_reconstruction_demo.png - STFT perfect reconstruction")
        print("  4. phase_vocoder_demo.png - Time-stretching demonstration")
        print("  5. mel_spectrogram_comparison.png - Linear vs mel-scale comparison")
        print("  6. advanced_spectrogram_analysis.png - Comprehensive analysis")
        
        print(f"\nAll demonstrations completed successfully!")
        
    except ImportError as e:
        print(f"Import error: {e}")
        print("Make sure the haystack_fft package is properly installed.")
    except Exception as e:
        print(f"Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()