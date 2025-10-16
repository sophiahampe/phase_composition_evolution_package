from setuptools import setup, find_packages

setup(
    name="phase_composition_evolution_package",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "flory",
        "threadpoolctl" # required for parallel execution
    ],
    python_requires=">=3.8",
    author="Sophia Hampe",
    description="Evolution of interaction matrices towards target phase compositions using Flory-Huggins theory",
)