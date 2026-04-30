from setuptools import setup, find_packages

setup(
    name="mcnn-crowd-counting",
    version="1.0.0",
    description="MCNN: Multi-Column CNN for Single-Image Crowd Counting (CVPR 2016)",
    author="pengangang",
    packages=find_packages(),
    python_requires=">=3.7",
    install_requires=[
        "torch>=1.9.0",
        "torchvision>=0.10.0",
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "Pillow>=8.0.0",
        "h5py>=3.0.0",
        "pyyaml>=5.4",
        "tqdm>=4.62",
    ],
)
