from setuptools import setup, find_packages
from pathlib import Path

setup(
    name='wigner_simulator',
    version='0.2.0',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'matplotlib'
    ],
    long_description=Path("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
)
