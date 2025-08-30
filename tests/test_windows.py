"""
Tests for window functions.
"""

import pytest
import numpy as np
from haystack_fft.windows import (
    rectangular, hann, hamming, blackman, bartlett,
    kaiser, tukey, get_window_gain, get_window_noise_gain
)


class TestWindowFunctions:
    """Test individual window functions."""
    
    def test_rectangular_window(self):
        """Test rectangular window."""
        N = 10
        window = rectangular(N)
        
        # Should be all ones
        np.testing.assert_array_equal(window, np.ones(N))
        
        # Test different lengths
        for length in [1, 5, 16, 100]:
            window = rectangular(length)
            assert len(window) == length
            np.testing.assert_array_equal(window, np.ones(length))
    
    def test_hann_window(self):
        """Test Hann window."""
        N = 10
        window = hann(N)
        
        assert len(window) == N
        
        # Should be zero at endpoints
        assert np.isclose(window[0], 0, atol=1e-10)
        assert np.isclose(window[-1], 0, atol=1e-10)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(window, window[::-1])
        
        # Maximum should be at center
        assert np.argmax(window) == N // 2
        assert window[N // 2] <= 1.0
    
    def test_hamming_window(self):
        """Test Hamming window."""
        N = 8
        window = hamming(N)
        
        assert len(window) == N
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(window, window[::-1])
        
        # First and last values should be equal (but not zero like Hann)
        assert np.isclose(window[0], window[-1])
        assert window[0] > 0  # Not zero like Hann
    
    def test_blackman_window(self):
        """Test Blackman window."""
        N = 12
        window = blackman(N)
        
        assert len(window) == N
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(window, window[::-1])
        
        # Should be approximately zero at endpoints
        assert np.abs(window[0]) < 1e-2
        assert np.abs(window[-1]) < 1e-2
        
        # Maximum should be at center
        assert np.argmax(window) == N // 2
    
    def test_bartlett_window(self):
        """Test Bartlett (triangular) window."""
        N = 11  # Odd length for cleaner testing
        window = bartlett(N)
        
        assert len(window) == N
        
        # Should be zero at endpoints
        assert np.isclose(window[0], 0, atol=1e-10)
        assert np.isclose(window[-1], 0, atol=1e-10)
        
        # Should be 1 at center for odd N
        center = N // 2
        assert np.isclose(window[center], 1.0)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(window, window[::-1])
        
        # Should increase linearly to center, then decrease
        for i in range(center):
            assert window[i] <= window[i + 1]
        for i in range(center, N - 1):
            assert window[i] >= window[i + 1]
    
    def test_kaiser_window(self):
        """Test Kaiser window."""
        N = 10
        beta = 5.0
        window = kaiser(N, beta)
        
        assert len(window) == N
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(window, window[::-1])
        
        # Maximum should be at center
        assert np.argmax(window) == N // 2
        
        # Test different beta values
        window_low_beta = kaiser(N, 0.5)
        window_high_beta = kaiser(N, 10.0)
        
        # Higher beta should give more concentrated window
        assert window_high_beta[0] < window_low_beta[0]
    
    def test_tukey_window(self):
        """Test Tukey window."""
        N = 20
        
        # Test different alpha values
        alpha_values = [0.0, 0.5, 1.0]
        
        for alpha in alpha_values:
            window = tukey(N, alpha)
            assert len(window) == N
            
            if alpha == 0.0:
                # Should be rectangular
                np.testing.assert_array_almost_equal(window, rectangular(N))
            elif alpha == 1.0:
                # Should be similar to Hann
                hann_window = hann(N)
                # Allow for some difference due to different normalization
                correlation = np.corrcoef(window, hann_window)[0, 1]
                assert correlation > 0.9
    
    def test_window_edge_cases(self):
        """Test window functions with edge case lengths."""
        # Length 1
        for window_func in [rectangular, hann, hamming, blackman, bartlett]:
            window = window_func(1)
            assert len(window) == 1
            assert window[0] > 0  # Should be positive
        
        # Length 2
        for window_func in [rectangular, hann, hamming, blackman, bartlett]:
            window = window_func(2)
            assert len(window) == 2
            # Should be symmetric
            assert np.isclose(window[0], window[1]) or (
                window_func in [hann, blackman]  # These can have zeros
            )


class TestWindowProperties:
    """Test window function properties and calculations."""
    
    def test_window_gain_rectangular(self):
        """Test coherent gain calculation for rectangular window."""
        N = 10
        window = rectangular(N)
        gain = get_window_gain(window)
        
        # Rectangular window should have gain of 1
        assert np.isclose(gain, 1.0)
    
    def test_window_gain_hann(self):
        """Test coherent gain calculation for Hann window."""
        N = 100
        window = hann(N)
        gain = get_window_gain(window)
        
        # Hann window should have gain of approximately 2
        assert np.isclose(gain, 2.0, rtol=0.01)
    
    def test_noise_gain_rectangular(self):
        """Test noise gain calculation for rectangular window."""
        N = 10
        window = rectangular(N)
        noise_gain = get_window_noise_gain(window)
        
        # Rectangular window should have noise gain of 1
        assert np.isclose(noise_gain, 1.0)
    
    def test_noise_gain_properties(self):
        """Test that noise gain is always >= 1."""
        N = 50
        window_funcs = [rectangular, hann, hamming, blackman, bartlett]
        
        for window_func in window_funcs:
            window = window_func(N)
            noise_gain = get_window_noise_gain(window)
            assert noise_gain >= 1.0
    
    def test_window_normalization(self):
        """Test that all windows have reasonable amplitude ranges."""
        N = 100
        window_funcs = [
            rectangular, hann, hamming, blackman, bartlett,
            lambda n: kaiser(n, 5.0), lambda n: tukey(n, 0.5)
        ]
        
        for window_func in window_funcs:
            window = window_func(N)
            
            # All values should be between 0 and 1
            assert np.all(window >= 0)
            assert np.all(window <= 1)
            
            # Should have at least one value close to maximum
            assert np.max(window) > 0.9


class TestWindowComparisons:
    """Test relative properties of different windows."""
    
    def test_sidelobe_suppression_order(self):
        """Test that windows are ordered correctly by sidelobe suppression."""
        N = 256
        
        # Generate windows
        rect_window = rectangular(N)
        hann_window = hann(N)
        hamming_window = hamming(N)
        blackman_window = blackman(N)
        
        # Compute their frequency responses
        pad_length = N * 4
        windows = {
            'rectangular': rect_window,
            'hann': hann_window,
            'hamming': hamming_window,
            'blackman': blackman_window
        }
        
        responses = {}
        for name, window in windows.items():
            # Zero-pad and compute FFT
            padded = np.concatenate([window, np.zeros(pad_length - N)])
            response = np.abs(np.fft.fft(padded))
            # Convert to dB and normalize
            response_db = 20 * np.log10(response / np.max(response))
            responses[name] = response_db
        
        # Check that Blackman has better sidelobe suppression than Hann
        # (This is a simplified check - in practice you'd look at specific sidelobe levels)
        blackman_min = np.min(responses['blackman'][N//8:])  # Skip main lobe
        hann_min = np.min(responses['hann'][N//8:])
        
        # Blackman should have lower (more negative) sidelobes
        assert blackman_min < hann_min
    
    def test_main_lobe_width_order(self):
        """Test relative main lobe widths."""
        N = 128
        
        rect_window = rectangular(N)
        hann_window = hann(N)
        blackman_window = blackman(N)
        
        # Compute frequency responses
        responses = {}
        for name, window in [('rect', rect_window), ('hann', hann_window), ('blackman', blackman_window)]:
            response = np.abs(np.fft.fft(window, N * 4))
            responses[name] = response
        
        # Find -3dB points (rough main lobe width estimate)
        def find_3db_width(response):
            peak_idx = np.argmax(response)
            peak_val = response[peak_idx]
            threshold = peak_val / np.sqrt(2)  # -3dB point
            
            # Find points on either side of peak
            left_idx = peak_idx
            while left_idx > 0 and response[left_idx] > threshold:
                left_idx -= 1
            
            right_idx = peak_idx
            while right_idx < len(response) - 1 and response[right_idx] > threshold:
                right_idx += 1
            
            return right_idx - left_idx
        
        rect_width = find_3db_width(responses['rect'])
        hann_width = find_3db_width(responses['hann'])
        blackman_width = find_3db_width(responses['blackman'])
        
        # Main lobe should get wider: rectangular < Hann < Blackman
        assert rect_width < hann_width
        assert hann_width < blackman_width


class TestWindowParametricFunctions:
    """Test parametric window functions."""
    
    def test_kaiser_beta_effect(self):
        """Test effect of beta parameter on Kaiser window."""
        N = 50
        beta_values = [0, 2, 5, 10]
        
        windows = [kaiser(N, beta) for beta in beta_values]
        
        # Higher beta should give more concentrated windows
        for i in range(len(beta_values) - 1):
            # Compare edge values - higher beta should have lower edges
            assert windows[i+1][0] <= windows[i][0]
            assert windows[i+1][-1] <= windows[i][-1]
    
    def test_tukey_alpha_effect(self):
        """Test effect of alpha parameter on Tukey window."""
        N = 40
        alpha_values = [0.0, 0.25, 0.5, 0.75, 1.0]
        
        for alpha in alpha_values:
            window = tukey(N, alpha)
            
            if alpha == 0.0:
                # Should be rectangular
                np.testing.assert_array_almost_equal(window, np.ones(N))
            elif alpha == 1.0:
                # Should have tapered edges throughout
                assert window[0] < 0.1  # Very small at edges
                assert window[-1] < 0.1
            else:
                # Should have flat middle section for alpha < 1
                middle_start = int(alpha * N / 2)
                middle_end = N - middle_start
                if middle_end > middle_start:
                    # Check that middle section is approximately flat
                    middle_section = window[middle_start:middle_end]
                    assert np.all(np.abs(middle_section - 1.0) < 1e-10)


class TestWindowErrorHandling:
    """Test error handling in window functions."""
    
    def test_zero_length_window(self):
        """Test behavior with zero-length windows."""
        for window_func in [rectangular, hann, hamming, blackman, bartlett]:
            window = window_func(0)
            assert len(window) == 0
    
    def test_negative_length_window(self):
        """Test behavior with negative-length windows."""
        # Most implementations should handle this gracefully or raise appropriate errors
        for window_func in [rectangular, hann, hamming, blackman, bartlett]:
            try:
                window = window_func(-1)
                # If it doesn't raise an error, it should return empty array
                assert len(window) == 0
            except (ValueError, IndexError):
                # This is also acceptable behavior
                pass
    
    def test_kaiser_invalid_beta(self):
        """Test Kaiser window with edge case beta values."""
        N = 10
        
        # Beta = 0 should work (becomes rectangular-like)
        window = kaiser(N, 0)
        assert len(window) == N
        
        # Negative beta - behavior may vary but shouldn't crash
        try:
            window = kaiser(N, -1)
            assert len(window) == N
        except (ValueError, RuntimeWarning):
            pass  # Acceptable to raise error for negative beta
    
    def test_tukey_invalid_alpha(self):
        """Test Tukey window with invalid alpha values."""
        N = 10
        
        # Alpha > 1 should be handled (typically clipped to 1)
        window = tukey(N, 1.5)
        assert len(window) == N
        
        # Alpha < 0 should be handled (typically clipped to 0)  
        window = tukey(N, -0.5)
        assert len(window) == N