from setuptools import setup, find_packages

setup(
    name="azul",
    version="0.1.0",
    description="Azul board game implementation with reinforcement learning AI",
    author="Javier",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "torch>=2.0.0",
        "pyyaml>=6.0",
        "textual>=0.50.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "jupyter>=1.0.0",
            "notebook>=7.0.0",
        ],
    },
    python_requires=">=3.10",
)
