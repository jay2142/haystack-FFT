"""
Tests for spectrogram functionality.
"""

import pytest
import numpy as np
from haystack_fft.spectrogram import (
    SpectrogramConfig, stft, istft, spectrogram, 
    phase_vocoder, mel_spectrogram,
    _hz_to_mel, _mel_to_hz, _create_mel_filterbank
)
from haystack_fft.utils import generate_signal, generate_noise


class TestSpectrogramConfig:
    """Test spectrogram configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = SpectrogramConfig()
        
        assert config.window_size == 1024
        assert config.hop_size == 256  # window_size // 4
        assert config.window_type == "hann"
        assert config.nfft == 1024  # Next power of 2 >= window_size
        assert config.detrend == "constant"
        assert config.scaling == "density"
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = SpectrogramConfig(
            window_size=512,
            hop_size=128,
            window_type="hamming",
            nfft=1024,
            detrend="linear",
            scaling="spectrum"
        )
        
        assert config.window_size == 512
        assert config.hop_size == 128
        assert config.window_type == "hamming"
        assert config.nfft == 1024
        assert config.detrend == "linear"
        assert config.scaling == "spectrum"
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Test negative hop_size
        with pytest.raises(ValueError):
            SpectrogramConfig(hop_size=-1)
        
        # Test zero window_size
        with pytest.raises(ValueError):
            SpectrogramConfig(window_size=0)
        
        # Test nfft < window_size
        with pytest.raises(ValueError):
            SpectrogramConfig(window_size=1024, nfft=512)


class TestSTFT:
    """Test Short-Time Fourier Transform functionality."""
    
    def test_stft_basic(self):
        """Test basic STFT functionality."""
        # Simple sine wave
        sample_rate = 1000
        frequency = 100
        duration = 1.0
        
        signal = generate_signal(frequency, duration, sample_rate)
        config = SpectrogramConfig(window_size=256, hop_size=64)
        
        frequencies, times, stft_matrix = stft(signal, config, sample_rate)
        
        # Check dimensions
        expected_freq_bins = config.nfft // 2 + 1
        expected_time_bins = 1 + (len(signal) - config.window_size) // config.hop_size
        
        assert len(frequencies) == expected_freq_bins
        assert len(times) == expected_time_bins
        assert stft_matrix.shape == (expected_freq_bins, expected_time_bins)
    
    def test_stft_frequency_detection(self):
        """Test that STFT correctly identifies signal frequency."""
        sample_rate = 1000
        frequency = 125  # Exact bin frequency
        duration = 1.0
        
        signal = generate_signal(frequency, duration, sample_rate)
        config = SpectrogramConfig(window_size=512, hop_size=128)
        
        frequencies, times, stft_matrix = stft(signal, config, sample_rate)
        
        # Find the frequency bin corresponding to our signal
        freq_bin = np.argmin(np.abs(frequencies - frequency))
        
        # The magnitude should be highest at this frequency
        magnitude_spectrum = np.abs(stft_matrix)
        avg_magnitude = np.mean(magnitude_spectrum, axis=1)
        
        # Check that the peak is at the expected frequency
        peak_bin = np.argmax(avg_magnitude)
        assert np.abs(peak_bin - freq_bin) <= 1  # Allow for small errors
    
    def test_stft_different_windows(self):
        """Test STFT with different window types."""
        signal = generate_signal(200, 1.0, 1000)
        
        window_types = ['rectangular', 'hann', 'hamming', 'blackman']
        
        for window_type in window_types:
            config = SpectrogramConfig(window_type=window_type)
            frequencies, times, stft_matrix = stft(signal, config, 1000)
            
            # Should not raise errors and produce valid output
            assert stft_matrix.shape[0] > 0
            assert stft_matrix.shape[1] > 0
            assert np.all(np.isfinite(stft_matrix))
    
    def test_stft_detrending(self):
        """Test different detrending options."""
        # Create signal with DC offset and linear trend
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2*np.pi*100*t) + 2.0 + 0.5*t  # DC + trend + signal
        
        detrend_methods = ['none', 'constant', 'linear']
        
        for method in detrend_methods:
            config = SpectrogramConfig(detrend=method)
            frequencies, times, stft_matrix = stft(signal, config, 1000)
            
            # Should produce valid results
            assert np.all(np.isfinite(stft_matrix))
    
    def test_stft_edge_cases(self):
        """Test STFT edge cases."""
        # Very short signal
        signal = np.array([1, 2, 3, 4])
        config = SpectrogramConfig(window_size=8)
        
        with pytest.raises(ValueError):
            stft(signal, config)
        
        # Signal exactly equal to window size
        signal = np.random.randn(256)
        config = SpectrogramConfig(window_size=256, hop_size=256)
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        assert stft_matrix.shape[1] == 1  # Only one window


class TestISTFT:
    """Test Inverse Short-Time Fourier Transform."""
    
    def test_istft_reconstruction(self):
        """Test that ISTFT reconstructs the original signal."""
        # Generate test signal
        sample_rate = 1000
        signal = (generate_signal(100, 1.0, sample_rate) + 
                 0.5 * generate_signal(200, 1.0, sample_rate))
        
        config = SpectrogramConfig(window_size=512, hop_size=128, window_type="hann")
        
        # Forward STFT
        frequencies, times, stft_matrix = stft(signal, config, sample_rate)
        
        # Inverse STFT
        reconstructed = istft(stft_matrix, config, sample_rate, length=len(signal))
        
        # Check reconstruction quality
        min_len = min(len(signal), len(reconstructed))
        error = np.mean((signal[:min_len] - reconstructed[:min_len]) ** 2)
        snr = 10 * np.log10(np.mean(signal[:min_len] ** 2) / error)
        
        # Should have very good reconstruction (SNR > 60 dB)
        assert snr > 60
    
    def test_istft_perfect_reconstruction_conditions(self):
        """Test perfect reconstruction with proper window overlap."""
        signal = generate_signal(440, 0.5, 8000)
        
        # Use parameters that satisfy perfect reconstruction conditions
        config = SpectrogramConfig(
            window_size=1024,
            hop_size=256,  # 75% overlap
            window_type="hann"
        )
        
        frequencies, times, stft_matrix = stft(signal, config, 8000)
        reconstructed = istft(stft_matrix, config, 8000, length=len(signal))
        
        # Perfect reconstruction should be very accurate
        min_len = min(len(signal), len(reconstructed))
        correlation = np.corrcoef(signal[:min_len], reconstructed[:min_len])[0, 1]
        
        assert correlation > 0.999


class TestSpectrogram:
    """Test spectrogram computation."""
    
    def test_spectrogram_basic(self):
        """Test basic spectrogram computation."""
        signal = generate_signal(250, 1.0, 1000)
        config = SpectrogramConfig(window_size=256, hop_size=64)
        
        frequencies, times, spec_matrix = spectrogram(signal, config, 1000)
        
        # Check that it returns power (real, non-negative)
        assert np.all(np.isreal(spec_matrix))
        assert np.all(spec_matrix >= 0)
        
        # Check dimensions match STFT
        frequencies_stft, times_stft, stft_matrix = stft(signal, config, 1000)
        expected_spec = np.abs(stft_matrix) ** 2
        
        assert spec_matrix.shape == expected_spec.shape
    
    def test_spectrogram_scaling(self):
        """Test different scaling options."""
        signal = generate_signal(100, 1.0, 1000)
        
        # Test density scaling
        config_density = SpectrogramConfig(scaling="density")
        _, _, spec_density = spectrogram(signal, config_density, 1000)
        
        # Test spectrum scaling
        config_spectrum = SpectrogramConfig(scaling="spectrum")
        _, _, spec_spectrum = spectrogram(signal, config_spectrum, 1000)
        
        # Both should be valid
        assert np.all(np.isfinite(spec_density))
        assert np.all(np.isfinite(spec_spectrum))
        
        # Density scaling should generally give smaller values
        assert np.mean(spec_density) < np.mean(spec_spectrum)


class TestPhaseVocoder:
    """Test phase vocoder functionality."""
    
    def test_phase_vocoder_time_stretching(self):
        """Test basic time stretching functionality."""
        # Create test signal
        signal = generate_signal(440, 1.0, 8000)
        config = SpectrogramConfig(window_size=1024, hop_size=256)
        
        # Compute STFT
        frequencies, times, stft_matrix = stft(signal, config, 8000)
        
        # Test different stretch factors
        stretch_factors = [0.5, 1.0, 1.5, 2.0]
        
        for factor in stretch_factors:
            stretched_stft = phase_vocoder(stft_matrix, factor, config)
            
            # Check output dimensions
            if factor == 1.0:
                # No stretching - should be identical
                np.testing.assert_array_almost_equal(stretched_stft, stft_matrix)
            else:
                # Different time dimension
                expected_time_frames = int(stft_matrix.shape[1] * factor)
                assert stretched_stft.shape[1] <= expected_time_frames + 1  # Allow small rounding
                assert stretched_stft.shape[0] == stft_matrix.shape[0]  # Same frequency bins
            
            # Should be finite
            assert np.all(np.isfinite(stretched_stft))
    
    def test_phase_vocoder_preservation(self):
        """Test that phase vocoder preserves spectral content."""
        signal = generate_signal(200, 2.0, 4000)
        config = SpectrogramConfig()
        
        frequencies, times, stft_matrix = stft(signal, config, 4000)
        
        # Time stretch by factor of 2
        stretched_stft = phase_vocoder(stft_matrix, 2.0, config)
        
        # Average magnitude spectrum should be similar
        orig_avg_spectrum = np.mean(np.abs(stft_matrix), axis=1)
        stretched_avg_spectrum = np.mean(np.abs(stretched_stft), axis=1)
        
        # Correlation should be high
        correlation = np.corrcoef(orig_avg_spectrum, stretched_avg_spectrum)[0, 1]
        assert correlation > 0.9


class TestMelSpectrogram:
    """Test mel-scale spectrogram functionality."""
    
    def test_mel_conversion_functions(self):
        """Test Hz to mel conversion and vice versa."""
        # Test known conversion points
        assert np.isclose(_hz_to_mel(0), 0)
        assert np.isclose(_hz_to_mel(1000), 1000)  # Approximately linear below 1000 Hz
        
        # Test round-trip conversion
        test_frequencies = np.array([100, 500, 1000, 2000, 4000, 8000])
        mel_values = _hz_to_mel(test_frequencies)
        recovered_hz = _mel_to_hz(mel_values)
        
        np.testing.assert_array_almost_equal(test_frequencies, recovered_hz)
    
    def test_mel_filterbank(self):
        """Test mel filterbank creation."""
        n_fft = 512
        sample_rate = 16000
        n_mels = 40
        fmin = 50
        fmax = 8000
        
        filterbank = _create_mel_filterbank(n_fft, sample_rate, n_mels, fmin, fmax)
        
        # Check dimensions
        assert filterbank.shape == (n_mels, n_fft // 2 + 1)
        
        # Check that filters are non-negative
        assert np.all(filterbank >= 0)
        
        # Check that each filter has reasonable energy
        filter_energies = np.sum(filterbank, axis=1)
        assert np.all(filter_energies > 0)
        
        # Filters should be roughly triangular (peak somewhere in middle)
        for i in range(n_mels):
            filter_response = filterbank[i]
            if np.max(filter_response) > 0:
                peak_idx = np.argmax(filter_response)
                assert peak_idx > 0  # Not at beginning
                assert peak_idx < len(filter_response) - 1  # Not at end
    
    def test_mel_spectrogram_basic(self):
        """Test basic mel spectrogram computation."""
        signal = generate_signal(440, 1.0, 16000)
        config = SpectrogramConfig(window_size=1024, hop_size=256)
        
        mel_frequencies, times, mel_spec = mel_spectrogram(
            signal, config, 16000, n_mels=64, fmin=50, fmax=8000
        )
        
        # Check dimensions
        assert len(mel_frequencies) == 64
        assert mel_spec.shape == (64, len(times))
        
        # Check that output is non-negative
        assert np.all(mel_spec >= 0)
        
        # Check frequency range
        assert mel_frequencies[0] >= 50
        assert mel_frequencies[-1] <= 8000
        
        # Mel frequencies should be increasing
        assert np.all(np.diff(mel_frequencies) > 0)
    
    def test_mel_spectrogram_parameters(self):
        """Test mel spectrogram with different parameters."""
        signal = generate_noise(8000, "white", seed=42)
        config = SpectrogramConfig()
        
        # Test different numbers of mel bands
        for n_mels in [32, 64, 128]:
            mel_freqs, times, mel_spec = mel_spectrogram(
                signal, config, 8000, n_mels=n_mels
            )
            assert len(mel_freqs) == n_mels
            assert mel_spec.shape[0] == n_mels
        
        # Test different frequency ranges
        mel_freqs_narrow, _, mel_spec_narrow = mel_spectrogram(
            signal, config, 8000, n_mels=64, fmin=200, fmax=2000
        )
        
        assert mel_freqs_narrow[0] >= 200
        assert mel_freqs_narrow[-1] <= 2000


class TestSpectrogramEdgeCases:
    """Test edge cases and error handling."""
    
    def test_invalid_signal_dimensions(self):
        """Test error handling for invalid signal dimensions."""
        # 2D signal should raise error
        signal_2d = np.random.randn(10, 10)
        config = SpectrogramConfig()
        
        with pytest.raises(ValueError):
            stft(signal_2d, config)
    
    def test_invalid_window_type(self):
        """Test error handling for invalid window types."""
        signal = generate_signal(100, 1.0, 1000)
        config = SpectrogramConfig(window_type="invalid_window")
        
        with pytest.raises(ValueError):
            stft(signal, config, 1000)
    
    def test_invalid_detrend_method(self):
        """Test error handling for invalid detrend methods."""
        signal = generate_signal(100, 1.0, 1000)
        config = SpectrogramConfig(detrend="invalid_method")
        
        with pytest.raises(ValueError):
            stft(signal, config, 1000)
    
    def test_very_short_signals(self):
        """Test behavior with very short signals."""
        # Signal shorter than window
        signal = np.array([1, 2, 3])
        config = SpectrogramConfig(window_size=10)
        
        with pytest.raises(ValueError):
            stft(signal, config)
    
    def test_single_window_signal(self):
        """Test signal that fits in exactly one window."""
        window_size = 256
        signal = np.random.randn(window_size)
        config = SpectrogramConfig(window_size=window_size, hop_size=window_size)
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # Should have exactly one time frame
        assert stft_matrix.shape[1] == 1
        assert len(times) == 1
    
    def test_zero_signal(self):
        """Test behavior with zero signal."""
        signal = np.zeros(1000)
        config = SpectrogramConfig()
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # STFT of zero signal should be zero
        assert np.allclose(stft_matrix, 0)
    
    def test_constant_signal(self):
        """Test behavior with constant (DC) signal."""
        signal = np.ones(1000)
        config = SpectrogramConfig(detrend="constant")
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # With constant detrending, result should be near zero
        assert np.max(np.abs(stft_matrix)) < 1e-10


class TestSpectrogramNumericalStability:
    """Test numerical stability and precision."""
    
    def test_large_signals(self):
        """Test with large amplitude signals."""
        signal = 1e6 * generate_signal(100, 1.0, 1000)
        config = SpectrogramConfig()
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # Should not overflow or produce NaN
        assert np.all(np.isfinite(stft_matrix))
    
    def test_small_signals(self):
        """Test with very small amplitude signals."""
        signal = 1e-10 * generate_signal(100, 1.0, 1000)
        config = SpectrogramConfig()
        
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # Should not underflow to zero inappropriately
        assert np.all(np.isfinite(stft_matrix))
    
    def test_complex_input(self):
        """Test with complex input signals."""
        real_part = generate_signal(100, 1.0, 1000)
        imag_part = generate_signal(150, 1.0, 1000)
        signal = real_part + 1j * imag_part
        
        config = SpectrogramConfig()
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # Should handle complex input correctly
        assert np.all(np.isfinite(stft_matrix))
        
        # Should detect both frequency components
        magnitude_spectrum = np.mean(np.abs(stft_matrix), axis=1)
        
        # Find peaks around 100 Hz and 150 Hz
        freq_100_idx = np.argmin(np.abs(frequencies - 100))
        freq_150_idx = np.argmin(np.abs(frequencies - 150))
        
        # Both should be prominent
        assert magnitude_spectrum[freq_100_idx] > 0.1 * np.max(magnitude_spectrum)
        assert magnitude_spectrum[freq_150_idx] > 0.1 * np.max(magnitude_spectrum)