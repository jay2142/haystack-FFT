"""
Tests for core FFT functionality.
"""

import pytest
import numpy as np
from haystack_fft.core import (
    dft, idft, fft, ifft, rfft, 
    power_spectrum, magnitude_spectrum, phase_spectrum
)


class TestDFT:
    """Test the Discrete Fourier Transform implementation."""
    
    def test_dft_impulse(self):
        """Test DFT of impulse signal."""
        x = np.array([1, 0, 0, 0])
        X = dft(x)
        expected = np.array([1, 1, 1, 1])
        np.testing.assert_array_almost_equal(X, expected)
    
    def test_dft_constant(self):
        """Test DFT of constant signal."""
        x = np.array([1, 1, 1, 1])
        X = dft(x)
        expected = np.array([4, 0, 0, 0])
        np.testing.assert_array_almost_equal(X, expected)
    
    def test_dft_sine_wave(self):
        """Test DFT of a single frequency sine wave."""
        N = 8
        k = 1  # Frequency bin
        n = np.arange(N)
        x = np.sin(2 * np.pi * k * n / N)
        X = dft(x)
        
        # Energy should be concentrated at bins k and N-k
        assert np.abs(X[k]) > 1.0
        assert np.abs(X[N-k]) > 1.0
        assert np.abs(X[0]) < 1e-10
    
    def test_dft_linearity(self):
        """Test linearity property of DFT."""
        x1 = np.array([1, 2, 3, 4])
        x2 = np.array([0.5, 1.5, 2.5, 3.5])
        a, b = 2, 3
        
        X1 = dft(x1)
        X2 = dft(x2)
        X_combined = dft(a * x1 + b * x2)
        
        expected = a * X1 + b * X2
        np.testing.assert_array_almost_equal(X_combined, expected)
    
    def test_dft_symmetry_real(self):
        """Test conjugate symmetry for real input signals."""
        x = np.array([1, 2, 3, 2])  # Real signal
        X = dft(x)
        N = len(X)
        
        for k in range(1, N//2):
            assert np.isclose(X[k], np.conj(X[N-k]))


class TestIDFT:
    """Test the Inverse Discrete Fourier Transform implementation."""
    
    def test_idft_reconstruction(self):
        """Test that IDFT(DFT(x)) == x."""
        x = np.array([1, 2, 3, 4, 5])
        X = dft(x)
        x_reconstructed = idft(X)
        np.testing.assert_array_almost_equal(x, x_reconstructed)
    
    def test_idft_impulse_response(self):
        """Test IDFT of frequency domain impulse."""
        X = np.array([1, 0, 0, 0])
        x = idft(X)
        expected = np.array([0.25, 0.25, 0.25, 0.25])
        np.testing.assert_array_almost_equal(x, expected)


class TestFFT:
    """Test the Fast Fourier Transform implementation."""
    
    def test_fft_vs_dft_small(self):
        """Test that FFT matches DFT for small signals."""
        x = np.array([1, 2, 3, 4])
        
        X_dft = dft(x)
        X_fft = fft(x)[:len(x)]  # Truncate if zero-padded
        
        np.testing.assert_array_almost_equal(X_dft, X_fft)
    
    def test_fft_vs_dft_power_of_2(self):
        """Test FFT vs DFT for power-of-2 lengths."""
        for N in [8, 16, 32]:
            x = np.random.randn(N) + 1j * np.random.randn(N)
            
            X_dft = dft(x)
            X_fft = fft(x)
            
            np.testing.assert_array_almost_equal(X_dft, X_fft)
    
    def test_fft_zero_padding(self):
        """Test that FFT zero-pads correctly for non-power-of-2 lengths."""
        x = np.array([1, 2, 3])  # Length 3, not power of 2
        X = fft(x)
        
        # Should be zero-padded to length 4
        assert len(X) == 4
    
    def test_fft_performance_property(self):
        """Test that FFT preserves energy (Parseval's theorem)."""
        x = np.random.randn(16)
        X = fft(x)
        
        energy_time = np.sum(np.abs(x) ** 2)
        energy_freq = np.sum(np.abs(X) ** 2) / len(X)
        
        np.testing.assert_almost_equal(energy_time, energy_freq, decimal=10)


class TestIFFT:
    """Test the Inverse Fast Fourier Transform implementation."""
    
    def test_ifft_reconstruction(self):
        """Test that IFFT(FFT(x)) == x."""
        x = np.random.randn(16) + 1j * np.random.randn(16)
        X = fft(x)
        x_reconstructed = ifft(X)
        
        np.testing.assert_array_almost_equal(x, x_reconstructed)
    
    def test_ifft_real_signal(self):
        """Test IFFT reconstruction for real signals."""
        x = np.random.randn(8)
        X = fft(x)
        x_reconstructed = ifft(X)
        
        # Should be real (imaginary part near zero)
        assert np.allclose(np.imag(x_reconstructed), 0, atol=1e-10)
        np.testing.assert_array_almost_equal(x, np.real(x_reconstructed))


class TestRFFT:
    """Test the Real FFT implementation."""
    
    def test_rfft_length(self):
        """Test that RFFT returns correct length."""
        x = np.random.randn(10)
        X = rfft(x)
        
        # Should return N//2 + 1 samples for N-point real signal
        expected_length = len(x) // 2 + 1
        assert len(X) == expected_length
    
    def test_rfft_vs_fft(self):
        """Test that RFFT matches first half of FFT for real signals."""
        x = np.random.randn(16)
        
        X_fft = fft(x)
        X_rfft = rfft(x)
        
        expected_length = len(x) // 2 + 1
        np.testing.assert_array_almost_equal(X_rfft, X_fft[:expected_length])


class TestSpectrumFunctions:
    """Test spectrum analysis functions."""
    
    def test_power_spectrum(self):
        """Test power spectrum calculation."""
        # Single frequency signal
        N = 64
        k = 8  # Frequency bin
        n = np.arange(N)
        x = np.cos(2 * np.pi * k * n / N)
        
        P = power_spectrum(x)
        
        # Power should be concentrated at frequency bin k and N-k
        assert P[k] > 0.1 * N**2
        assert P[N-k] > 0.1 * N**2
        assert P[0] < 1e-10
    
    def test_magnitude_spectrum(self):
        """Test magnitude spectrum calculation."""
        x = np.array([1, 0, 0, 0])
        M = magnitude_spectrum(x)
        expected = np.array([1, 1, 1, 1])
        np.testing.assert_array_almost_equal(M, expected)
    
    def test_phase_spectrum(self):
        """Test phase spectrum calculation."""
        # Complex exponential e^(i*pi/4)
        x = np.array([np.exp(1j * np.pi / 4), 0, 0, 0])
        phi = phase_spectrum(x)
        
        # Phase should be pi/4 at DC
        assert np.isclose(phi[0], np.pi / 4)


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_empty_input(self):
        """Test behavior with empty input."""
        x = np.array([])
        with pytest.raises((ValueError, IndexError)):
            dft(x)
    
    def test_single_sample(self):
        """Test behavior with single sample."""
        x = np.array([5])
        X = dft(x)
        expected = np.array([5])
        np.testing.assert_array_almost_equal(X, expected)
    
    def test_complex_input(self):
        """Test that functions handle complex input correctly."""
        x = np.array([1+2j, 3+4j, 5+6j, 7+8j])
        
        # Should not raise errors
        X_dft = dft(x)
        X_fft = fft(x)
        x_reconstructed = idft(X_dft)
        
        np.testing.assert_array_almost_equal(x, x_reconstructed)
    
    def test_list_input(self):
        """Test that functions handle list input correctly."""
        x_list = [1, 2, 3, 4]
        x_array = np.array(x_list)
        
        X_list = dft(x_list)
        X_array = dft(x_array)
        
        np.testing.assert_array_almost_equal(X_list, X_array)