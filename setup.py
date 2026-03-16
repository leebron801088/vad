"""Package metadata for editable installs."""

from setuptools import find_packages, setup


setup(
    name="vad-clip-normal-only",
    version="0.1.0",
    description="Normal-only video anomaly detection with CLIP semantic manifold modeling",
    packages=find_packages(),
    include_package_data=True,
)
