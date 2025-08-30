from setuptools import setup, find_packages

setup(
    name="haystack-fft",
    version="0.1.0",
    author="Demo Author",
    author_email="demo@example.com",
    description="A lightweight Fast Fourier Transform library for educational purposes",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=[
        "numpy>=1.19.0",
        "matplotlib>=3.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "flake8",
        ]
    }
)