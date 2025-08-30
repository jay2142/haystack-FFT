"""
Tests for visualization functionality.
"""

import pytest
import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import patch, MagicMock

from haystack_fft.visualization import (
    SpectrogramPlotter, plot_stft_phases, plot_spectrogram_with_signal,
    plot_stft_reconstruction, create_spectrogram_animation
)
from haystack_fft.spectrogram import SpectrogramConfig, stft, spectrogram
from haystack_fft.utils import generate_signal


class TestSpectrogramPlotter:
    """Test SpectrogramPlotter class."""
    
    def test_plotter_initialization(self):
        """Test plotter initialization with different parameters."""
        # Default initialization
        plotter = SpectrogramPlotter()
        assert plotter.figsize == (12, 8)
        assert plotter.default_cmap == 'viridis'
        assert plotter.default_db_range == (-80, 0)
        
        # Custom initialization
        plotter = SpectrogramPlotter(figsize=(10, 6))
        assert plotter.figsize == (10, 6)
    
    @patch('matplotlib.pyplot.subplots')
    @patch('matplotlib.pyplot.colorbar')
    def test_plot_spectrogram_basic(self, mock_colorbar, mock_subplots):
        """Test basic spectrogram plotting."""
        # Mock matplotlib components
        mock_fig = MagicMock()
        mock_ax = MagicMock()
        mock_im = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_ax)
        mock_ax.imshow.return_value = mock_im
        
        # Create test data
        frequencies = np.linspace(0, 500, 100)
        times = np.linspace(0, 2, 50)
        spec_data = np.random.rand(100, 50)
        
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_spectrogram(frequencies, times, spec_data)
        
        # Verify that matplotlib functions were called
        mock_subplots.assert_called_once()
        mock_ax.imshow.assert_called_once()
        mock_colorbar.assert_called_once()
        
        # Check that labeling functions were called
        mock_ax.set_xlabel.assert_called()
        mock_ax.set_ylabel.assert_called()
        mock_ax.set_title.assert_called()
    
    def test_plot_spectrogram_parameters(self):
        """Test spectrogram plotting with different parameters."""
        # Create real test data for parameter testing
        signal = generate_signal(100, 1.0, 1000)
        config = SpectrogramConfig(window_size=256, hop_size=64)
        frequencies, times, spec_data = spectrogram(signal, config, 1000)
        
        plotter = SpectrogramPlotter()
        
        # Test with different parameters
        fig, ax, im = plotter.plot_spectrogram(
            frequencies, times, spec_data,
            title="Test Title",
            xlabel="Custom X",
            ylabel="Custom Y",
            db_scale=False,
            cmap="plasma"
        )
        
        # Should complete without errors
        assert fig is not None
        assert ax is not None
        assert im is not None
        
        plt.close(fig)
    
    def test_plot_spectrogram_db_scaling(self):
        """Test dB scaling in spectrogram plots."""
        frequencies = np.linspace(0, 500, 50)
        times = np.linspace(0, 1, 25)
        spec_data = np.random.rand(50, 25)
        
        plotter = SpectrogramPlotter()
        
        # Test with dB scaling
        fig1, ax1, im1 = plotter.plot_spectrogram(
            frequencies, times, spec_data, db_scale=True
        )
        
        # Test without dB scaling
        fig2, ax2, im2 = plotter.plot_spectrogram(
            frequencies, times, spec_data, db_scale=False
        )
        
        # Both should work
        assert fig1 is not None and fig2 is not None
        
        plt.close(fig1)
        plt.close(fig2)
    
    def test_plot_comparison(self):
        """Test comparison plotting functionality."""
        # Create test data
        frequencies = np.linspace(0, 500, 50)
        times = np.linspace(0, 1, 25)
        spec_data1 = np.random.rand(50, 25)
        spec_data2 = np.random.rand(50, 25) * 0.5
        
        spec1_data = (frequencies, times, spec_data1)
        spec2_data = (frequencies, times, spec_data2)
        
        plotter = SpectrogramPlotter()
        fig, (ax1, ax2) = plotter.plot_comparison(
            spec1_data, spec2_data,
            titles=("First", "Second")
        )
        
        assert fig is not None
        assert ax1 is not None
        assert ax2 is not None
        
        plt.close(fig)
    
    def test_plot_mel_spectrogram(self):
        """Test mel spectrogram plotting."""
        mel_frequencies = np.linspace(50, 8000, 64)
        times = np.linspace(0, 2, 50)
        mel_spec_data = np.random.rand(64, 50)
        
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_mel_spectrogram(
            mel_frequencies, times, mel_spec_data
        )
        
        assert fig is not None
        assert ax is not None
        assert im is not None
        
        plt.close(fig)
    
    @pytest.mark.skipif(True, reason="3D plotting requires additional mocking")
    def test_plot_3d_spectrogram(self):
        """Test 3D spectrogram plotting."""
        # This test would require mocking the 3D plotting components
        # Skip for now to avoid complex 3D matplotlib mocking
        pass


class TestStandalonePlottingFunctions:
    """Test standalone plotting functions."""
    
    def test_plot_stft_phases(self):
        """Test STFT phase plotting."""
        # Create test signal and compute STFT
        signal = generate_signal(200, 1.0, 1000)
        config = SpectrogramConfig(window_size=256, hop_size=64)
        frequencies, times, stft_matrix = stft(signal, config, 1000)
        
        # Test phase plotting
        fig, ax = plot_stft_phases(frequencies, times, stft_matrix)
        
        assert fig is not None
        assert ax is not None
        
        plt.close(fig)
        
        # Test with unwrapping disabled
        fig2, ax2 = plot_stft_phases(
            frequencies, times, stft_matrix, unwrap=False
        )
        
        assert fig2 is not None
        assert ax2 is not None
        
        plt.close(fig2)
    
    def test_plot_spectrogram_with_signal(self):
        """Test combined signal and spectrogram plotting."""
        # Create test data
        signal = generate_signal(150, 2.0, 1000)
        config = SpectrogramConfig(window_size=256, hop_size=64)
        frequencies, times, spec_data = spectrogram(signal, config, 1000)
        
        fig, (ax1, ax2) = plot_spectrogram_with_signal(
            signal, frequencies, times, spec_data, sample_rate=1000
        )
        
        assert fig is not None
        assert ax1 is not None  # Signal axis
        assert ax2 is not None  # Spectrogram axis
        
        plt.close(fig)
    
    def test_plot_stft_reconstruction(self):
        """Test STFT reconstruction comparison plotting."""
        # Create original and "reconstructed" signals
        original = generate_signal(300, 1.0, 2000)
        # Simulate slight reconstruction error
        reconstructed = original + 0.01 * np.random.randn(len(original))
        
        fig, (ax1, ax2, ax3) = plot_stft_reconstruction(
            original, reconstructed, sample_rate=2000
        )
        
        assert fig is not None
        assert ax1 is not None  # Original signal
        assert ax2 is not None  # Reconstructed signal  
        assert ax3 is not None  # Difference
        
        plt.close(fig)
    
    def test_plot_stft_reconstruction_different_lengths(self):
        """Test reconstruction plotting with different signal lengths."""
        original = generate_signal(400, 1.0, 1000)
        reconstructed = generate_signal(400, 0.8, 1000)  # Different length
        
        fig, axes = plot_stft_reconstruction(original, reconstructed, 1000)
        
        # Should handle different lengths gracefully
        assert fig is not None
        assert len(axes) == 3
        
        plt.close(fig)


class TestAnimationFunctions:
    """Test animation functionality."""
    
    @pytest.mark.skipif(True, reason="Animation testing requires complex mocking")
    def test_create_spectrogram_animation(self):
        """Test spectrogram animation creation."""
        # Animation testing would require extensive matplotlib animation mocking
        # Skip for now to keep tests simple and focused
        pass


class TestVisualizationDataHandling:
    """Test how visualization functions handle different data types."""
    
    def test_complex_stft_visualization(self):
        """Test visualization with complex STFT data."""
        # Create complex STFT matrix
        frequencies = np.linspace(0, 500, 100)
        times = np.linspace(0, 1, 50)
        
        # Create complex data with magnitude and phase
        magnitude = np.random.rand(100, 50)
        phase = np.random.uniform(-np.pi, np.pi, (100, 50))
        stft_matrix = magnitude * np.exp(1j * phase)
        
        # Test phase plotting
        fig, ax = plot_stft_phases(frequencies, times, stft_matrix)
        assert fig is not None
        
        plt.close(fig)
    
    def test_edge_case_data(self):
        """Test visualization with edge case data."""
        # Very small spectrogram
        frequencies = np.array([0, 250, 500])
        times = np.array([0, 0.5, 1.0])
        spec_data = np.array([[1, 2, 1], [3, 4, 2], [1, 1, 1]])
        
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_spectrogram(frequencies, times, spec_data)
        
        assert fig is not None
        plt.close(fig)
        
        # All-zero spectrogram
        zero_spec = np.zeros((10, 20))
        frequencies_zero = np.linspace(0, 1000, 10)
        times_zero = np.linspace(0, 2, 20)
        
        fig2, ax2, im2 = plotter.plot_spectrogram(
            frequencies_zero, times_zero, zero_spec
        )
        
        assert fig2 is not None
        plt.close(fig2)
    
    def test_nan_and_inf_handling(self):
        """Test handling of NaN and infinite values."""
        frequencies = np.linspace(0, 500, 50)
        times = np.linspace(0, 1, 25)
        spec_data = np.random.rand(50, 25)
        
        # Introduce some NaN and inf values
        spec_data[0, 0] = np.nan
        spec_data[1, 1] = np.inf
        spec_data[2, 2] = -np.inf
        
        plotter = SpectrogramPlotter()
        
        # Should handle gracefully (matplotlib typically handles NaN/inf)
        fig, ax, im = plotter.plot_spectrogram(frequencies, times, spec_data)
        assert fig is not None
        
        plt.close(fig)
    
    def test_single_time_frame(self):
        """Test visualization with single time frame."""
        frequencies = np.linspace(0, 1000, 100)
        times = np.array([0.5])  # Single time point
        spec_data = np.random.rand(100, 1)
        
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_spectrogram(frequencies, times, spec_data)
        
        assert fig is not None
        plt.close(fig)
    
    def test_single_frequency_bin(self):
        """Test visualization with single frequency bin."""
        frequencies = np.array([440])  # Single frequency
        times = np.linspace(0, 2, 50)
        spec_data = np.random.rand(1, 50)
        
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_spectrogram(frequencies, times, spec_data)
        
        assert fig is not None
        plt.close(fig)


class TestVisualizationIntegration:
    """Test integration between visualization and core spectrogram functions."""
    
    def test_full_pipeline_visualization(self):
        """Test complete pipeline from signal to visualization."""
        # Create a realistic test signal
        sample_rate = 2000
        duration = 2.0
        
        # Multi-component signal
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        signal = (np.sin(2*np.pi*200*t) +  # 200 Hz
                 0.5*np.sin(2*np.pi*400*t) +  # 400 Hz
                 0.3*np.sin(2*np.pi*600*t))   # 600 Hz
        
        # Add some noise
        signal += 0.1 * np.random.randn(len(signal))
        
        # Compute spectrogram
        config = SpectrogramConfig(window_size=512, hop_size=128)
        frequencies, times, spec_data = spectrogram(signal, config, sample_rate)
        
        # Test various visualizations
        plotter = SpectrogramPlotter()
        
        # Basic spectrogram
        fig1, ax1, im1 = plotter.plot_spectrogram(frequencies, times, spec_data)
        assert fig1 is not None
        plt.close(fig1)
        
        # Signal with spectrogram
        fig2, (ax2a, ax2b) = plot_spectrogram_with_signal(
            signal, frequencies, times, spec_data, sample_rate
        )
        assert fig2 is not None
        plt.close(fig2)
        
        # STFT phases
        frequencies_stft, times_stft, stft_matrix = stft(signal, config, sample_rate)
        fig3, ax3 = plot_stft_phases(frequencies_stft, times_stft, stft_matrix)
        assert fig3 is not None
        plt.close(fig3)
    
    def test_mel_spectrogram_visualization_integration(self):
        """Test mel spectrogram visualization integration."""
        from haystack_fft.spectrogram import mel_spectrogram
        
        # Create test signal with harmonic content
        sample_rate = 16000
        duration = 1.5
        signal = generate_signal(440, duration, sample_rate)  # A4 note
        
        # Add harmonics
        signal += 0.5 * generate_signal(880, duration, sample_rate)   # A5
        signal += 0.3 * generate_signal(1320, duration, sample_rate)  # E6
        
        # Compute mel spectrogram
        config = SpectrogramConfig(window_size=1024, hop_size=256)
        mel_frequencies, times, mel_spec = mel_spectrogram(
            signal, config, sample_rate, n_mels=64
        )
        
        # Visualize
        plotter = SpectrogramPlotter()
        fig, ax, im = plotter.plot_mel_spectrogram(
            mel_frequencies, times, mel_spec
        )
        
        assert fig is not None
        plt.close(fig)
    
    def test_visualization_parameter_consistency(self):
        """Test that visualization parameters are handled consistently."""
        # Create test data
        signal = generate_signal(300, 1.0, 2000)
        config = SpectrogramConfig()
        frequencies, times, spec_data = spectrogram(signal, config, 2000)
        
        plotter = SpectrogramPlotter()
        
        # Test various parameter combinations
        parameter_sets = [
            {'db_scale': True, 'db_range': (-60, 0)},
            {'db_scale': True, 'db_range': (-80, -20)},
            {'db_scale': False},
            {'cmap': 'plasma'},
            {'cmap': 'magma'},
            {'interpolation': 'bilinear'},
            {'interpolation': 'bicubic'}
        ]
        
        for params in parameter_sets:
            fig, ax, im = plotter.plot_spectrogram(
                frequencies, times, spec_data, **params
            )
            assert fig is not None
            plt.close(fig)


class TestVisualizationErrorHandling:
    """Test error handling in visualization functions."""
    
    def test_mismatched_dimensions(self):
        """Test error handling for mismatched dimensions."""
        frequencies = np.linspace(0, 500, 50)
        times = np.linspace(0, 1, 25)
        
        # Wrong spectrogram dimensions
        wrong_spec = np.random.rand(40, 25)  # Should be (50, 25)
        
        plotter = SpectrogramPlotter()
        
        # matplotlib should handle dimension mismatches in imshow
        # This might not raise an error but could produce unexpected results
        try:
            fig, ax, im = plotter.plot_spectrogram(frequencies, times, wrong_spec)
            plt.close(fig)
        except (ValueError, IndexError):
            # Either error is acceptable for dimension mismatch
            pass
    
    def test_empty_data(self):
        """Test handling of empty data arrays."""
        empty_freq = np.array([])
        empty_times = np.array([])
        empty_spec = np.array([]).reshape(0, 0)
        
        plotter = SpectrogramPlotter()
        
        # Should handle empty data gracefully or raise appropriate error
        try:
            fig, ax, im = plotter.plot_spectrogram(empty_freq, empty_times, empty_spec)
            plt.close(fig)
        except (ValueError, IndexError):
            # Error is acceptable for empty data
            pass
    
    def test_invalid_db_range(self):
        """Test handling of invalid dB ranges."""
        frequencies = np.linspace(0, 500, 50)
        times = np.linspace(0, 1, 25)
        spec_data = np.random.rand(50, 25)
        
        plotter = SpectrogramPlotter()
        
        # Test with invalid dB range (min > max)
        fig, ax, im = plotter.plot_spectrogram(
            frequencies, times, spec_data, 
            db_scale=True, db_range=(0, -60)  # Invalid: max < min
        )
        
        # Should still create plot (matplotlib handles invalid ranges)
        assert fig is not None
        plt.close(fig)