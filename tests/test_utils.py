"""
Tests for utility functions.
"""

import pytest
import numpy as np
from haystack_fft.utils import (
    generate_signal, generate_noise, generate_chirp, apply_window,
    zero_pad, next_power_of_2, db_to_magnitude, magnitude_to_db,
    frequency_bins, find_peaks
)


class TestSignalGeneration:
    """Test signal generation functions."""
    
    def test_generate_signal_sine(self):
        """Test sine wave generation."""
        freq = 440
        duration = 1.0
        sample_rate = 8000
        
        signal = generate_signal(freq, duration, sample_rate, signal_type="sine")
        
        assert len(signal) == sample_rate * duration
        assert np.abs(np.max(signal)) <= 1.0  # Default amplitude
        assert np.abs(np.min(signal)) <= 1.0
    
    def test_generate_signal_cosine(self):
        """Test cosine wave generation."""
        freq = 100
        duration = 0.5
        sample_rate = 1000
        
        signal = generate_signal(freq, duration, sample_rate, signal_type="cosine")
        
        # Cosine should start at amplitude (phase = 0)
        assert np.isclose(signal[0], 1.0, atol=1e-10)
    
    def test_generate_signal_square(self):
        """Test square wave generation."""
        freq = 10
        duration = 1.0
        sample_rate = 1000
        
        signal = generate_signal(freq, duration, sample_rate, signal_type="square")
        
        # Square wave should only have values ±1
        unique_values = np.unique(np.round(signal, 10))
        assert len(unique_values) <= 2
        assert 1.0 in unique_values or -1.0 in unique_values
    
    def test_generate_signal_sawtooth(self):
        """Test sawtooth wave generation."""
        freq = 5
        duration = 1.0
        sample_rate = 100
        
        signal = generate_signal(freq, duration, sample_rate, signal_type="sawtooth")
        
        assert len(signal) == sample_rate * duration
        assert np.max(signal) <= 1.0
        assert np.min(signal) >= -1.0
    
    def test_generate_signal_amplitude_phase(self):
        """Test amplitude and phase parameters."""
        freq = 50
        duration = 0.1
        sample_rate = 1000
        amplitude = 2.5
        phase = np.pi / 2
        
        signal = generate_signal(freq, duration, sample_rate, 
                               amplitude=amplitude, phase=phase, signal_type="sine")
        
        # With pi/2 phase shift, sine becomes cosine
        # First sample should be approximately amplitude
        assert np.isclose(signal[0], amplitude, atol=1e-10)
    
    def test_generate_signal_invalid_type(self):
        """Test error handling for invalid signal type."""
        with pytest.raises(ValueError):
            generate_signal(100, 1.0, 1000, signal_type="invalid")


class TestNoiseGeneration:
    """Test noise generation functions."""
    
    def test_generate_noise_white(self):
        """Test white noise generation."""
        length = 1000
        amplitude = 2.0
        seed = 42
        
        noise = generate_noise(length, "white", amplitude, seed)
        
        assert len(noise) == length
        # Check that it's approximately centered around zero
        assert np.abs(np.mean(noise)) < 0.2  # Should be close to zero
    
    def test_generate_noise_pink(self):
        """Test pink noise generation."""
        length = 1000
        noise = generate_noise(length, "pink", amplitude=1.0, seed=42)
        
        assert len(noise) == length
    
    def test_generate_noise_reproducible(self):
        """Test that noise generation is reproducible with same seed."""
        length = 100
        seed = 123
        
        noise1 = generate_noise(length, "white", seed=seed)
        noise2 = generate_noise(length, "white", seed=seed)
        
        np.testing.assert_array_equal(noise1, noise2)
    
    def test_generate_noise_invalid_type(self):
        """Test error handling for invalid noise type."""
        with pytest.raises(ValueError):
            generate_noise(100, "blue")


class TestChirpGeneration:
    """Test chirp signal generation."""
    
    def test_generate_chirp_linear(self):
        """Test linear chirp generation."""
        start_freq = 100
        end_freq = 500
        duration = 2.0
        sample_rate = 2000
        
        chirp = generate_chirp(start_freq, end_freq, duration, sample_rate, "linear")
        
        assert len(chirp) == int(sample_rate * duration)
        assert np.max(chirp) <= 1.0
        assert np.min(chirp) >= -1.0
    
    def test_generate_chirp_logarithmic(self):
        """Test logarithmic chirp generation."""
        start_freq = 50
        end_freq = 1000
        duration = 1.0
        sample_rate = 4000
        
        chirp = generate_chirp(start_freq, end_freq, duration, sample_rate, "logarithmic")
        
        assert len(chirp) == sample_rate
    
    def test_generate_chirp_invalid_method(self):
        """Test error handling for invalid chirp method."""
        with pytest.raises(ValueError):
            generate_chirp(100, 500, 1.0, method="invalid")


class TestWindowing:
    """Test windowing functions."""
    
    def test_apply_window_hann(self):
        """Test Hann window application."""
        signal = np.ones(10)
        windowed = apply_window(signal, "hann")
        
        # Hann window should be zero at endpoints
        assert np.isclose(windowed[0], 0, atol=1e-10)
        assert np.isclose(windowed[-1], 0, atol=1e-10)
        
        # Maximum should be in the middle
        assert np.argmax(windowed) == len(windowed) // 2
    
    def test_apply_window_rectangular(self):
        """Test rectangular window (should not change signal)."""
        signal = np.array([1, 2, 3, 4, 5])
        windowed = apply_window(signal, "rectangular")
        
        np.testing.assert_array_equal(signal, windowed)
    
    def test_apply_window_invalid_type(self):
        """Test error handling for invalid window type."""
        signal = np.array([1, 2, 3])
        
        with pytest.raises(ValueError):
            apply_window(signal, "invalid_window")


class TestUtilityFunctions:
    """Test miscellaneous utility functions."""
    
    def test_zero_pad_extend(self):
        """Test zero padding to extend signal."""
        signal = np.array([1, 2, 3])
        target_length = 5
        
        padded = zero_pad(signal, target_length)
        
        expected = np.array([1, 2, 3, 0, 0])
        np.testing.assert_array_equal(padded, expected)
    
    def test_zero_pad_truncate(self):
        """Test zero padding to truncate signal."""
        signal = np.array([1, 2, 3, 4, 5])
        target_length = 3
        
        padded = zero_pad(signal, target_length)
        
        expected = np.array([1, 2, 3])
        np.testing.assert_array_equal(padded, expected)
    
    def test_next_power_of_2(self):
        """Test next power of 2 calculation."""
        test_cases = [
            (1, 1), (2, 2), (3, 4), (4, 4),
            (5, 8), (8, 8), (9, 16), (15, 16),
            (16, 16), (17, 32), (100, 128)
        ]
        
        for input_val, expected in test_cases:
            assert next_power_of_2(input_val) == expected
    
    def test_db_magnitude_conversion(self):
        """Test dB to magnitude conversion and vice versa."""
        # Test some known values
        assert np.isclose(db_to_magnitude(0), 1.0)
        assert np.isclose(db_to_magnitude(20), 10.0)
        assert np.isclose(db_to_magnitude(-20), 0.1)
        
        assert np.isclose(magnitude_to_db(1.0), 0.0)
        assert np.isclose(magnitude_to_db(10.0), 20.0)
        assert np.isclose(magnitude_to_db(0.1), -20.0)
    
    def test_db_magnitude_roundtrip(self):
        """Test that dB conversion is reversible."""
        magnitudes = np.array([0.1, 1.0, 5.0, 10.0, 100.0])
        
        db_values = magnitude_to_db(magnitudes)
        recovered_magnitudes = db_to_magnitude(db_values)
        
        np.testing.assert_array_almost_equal(magnitudes, recovered_magnitudes)
    
    def test_frequency_bins(self):
        """Test frequency bin calculation."""
        n_samples = 8
        sample_rate = 1000
        
        freqs = frequency_bins(n_samples, sample_rate)
        
        expected = np.array([0, 125, 250, 375, -500, -375, -250, -125])
        np.testing.assert_array_equal(freqs, expected)
    
    def test_find_peaks_simple(self):
        """Test simple peak detection."""
        # Create spectrum with clear peaks
        spectrum = np.array([0, 0, 5, 0, 0, 8, 0, 0, 3, 0])
        
        peaks, values = find_peaks(spectrum, threshold=1.0)
        
        expected_peaks = np.array([2, 5, 8])
        expected_values = np.array([5, 8, 3])
        
        np.testing.assert_array_equal(peaks, expected_peaks)
        np.testing.assert_array_equal(values, expected_values)
    
    def test_find_peaks_min_distance(self):
        """Test peak detection with minimum distance constraint."""
        spectrum = np.array([0, 5, 6, 5, 0, 8, 7, 0])
        
        peaks, values = find_peaks(spectrum, threshold=1.0, min_distance=3)
        
        # Should only find peaks that are at least 3 samples apart
        assert len(peaks) <= 2
    
    def test_find_peaks_no_threshold(self):
        """Test peak detection without explicit threshold."""
        spectrum = np.array([0, 1, 10, 1, 0])
        
        peaks, values = find_peaks(spectrum)  # Uses default threshold
        
        # Should find the prominent peak at index 2
        assert 2 in peaks


class TestEdgeCases:
    """Test edge cases in utility functions."""
    
    def test_zero_duration_signal(self):
        """Test signal generation with zero duration."""
        signal = generate_signal(440, 0, 1000)
        assert len(signal) == 0
    
    def test_very_short_signal(self):
        """Test operations on very short signals."""
        signal = np.array([1])
        
        # Should not raise errors
        windowed = apply_window(signal, "hann")
        padded = zero_pad(signal, 5)
        
        assert len(windowed) == 1
        assert len(padded) == 5
    
    def test_negative_frequencies_chirp(self):
        """Test chirp with negative frequency range."""
        # This should still work (frequencies can go negative)
        chirp = generate_chirp(-100, 100, 1.0, 1000)
        assert len(chirp) == 1000