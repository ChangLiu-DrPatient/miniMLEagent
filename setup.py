from setuptools import find_packages, setup

with open("requirements.txt", "r") as f:
    requirements = f.read().splitlines()

setup(
    name="tsagent",
    version="0.1.0",
    author="TimeSeriesGym Research",
    description="Time Series Agent",
    packages=find_packages(),
    python_requires=">=3.11",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "tsagent = tsagent.manager:main",
        ],
    },
)
