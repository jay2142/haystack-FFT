# Haystack FFT

A lightweight Fast Fourier Transform library for educational and demonstration purposes.

## Features

- Pure Python implementation of FFT algorithms
- Support for both DFT and Cooley-Tukey FFT
- Windowing functions for signal preprocessing
- Example scripts and visualizations

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

```python
from haystack_fft import fft, dft
from haystack_fft.utils import generate_signal

# Generate a test signal
signal = generate_signal(frequency=440, duration=1.0, sample_rate=8000)

# Compute FFT
spectrum = fft(signal)

# Compute DFT (slower but educational)
spectrum_dft = dft(signal)
```

## Examples

See the `examples/` directory for complete usage examples.

## Testing

```bash
pytest tests/
```