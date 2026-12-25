"""Installation script.

The original project used a PEP 621 ``pyproject.toml``, which needs
setuptools 61+. The newest setuptools available for Python 3.6 is 59.6,
so this port uses a classic ``setup.py`` instead.
"""
from setuptools import setup, find_packages

setup(
    name='seismic-anomaly-lab',
    version='0.1.0',
    description='Research-only multi-station microtremor anomaly analysis (Python 3.6 port)',
    # Step 1: allow Python 3.6 and newer.
    python_requires='>=3.6',
    # Step 2: install only the ``seismic_lab`` package (not the tests).
    packages=find_packages(include=['seismic_lab*']),
    # Step 3: minimum library versions. All of them still support Python 3.6:
    #   numpy 1.17        - first version with np.random.default_rng
    #   scipy 1.2         - first version where butter() accepts fs=
    #   pandas 1.0        - stable timezone-aware datetime handling
    #   scikit-learn 0.22 - IsolationForest with contamination='auto' as default behaviour
    #   matplotlib 3.0    - constrained_layout support
    install_requires=[
        'numpy>=1.17',
        'scipy>=1.2',
        'pandas>=1.0',
        'scikit-learn>=0.22',
        'matplotlib>=3.0',
    ],
    # Step 4: create the ``seismic-lab`` command, which calls cli.main().
    entry_points={'console_scripts': ['seismic-lab = seismic_lab.cli:main']},
)
