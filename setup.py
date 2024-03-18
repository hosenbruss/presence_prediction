from setuptools import setup, find_packages

setup(
    name="tud-presence-prediction",
    version="0.1.0",
    packages=find_packages(),
    package_data={
        "": ["*.txt"],
    },
    install_requires=[
        "pytorch-lightning",
        "scikit-learn",
        "holidays==0.14.2",
        "requests==2.28.0",
    ],
)
