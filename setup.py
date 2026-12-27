from setuptools import setup

setup(
    name="policy-gradient-recommender",
    version="0.1.0",
    description="REINFORCE and Plackett-Luce recommendation policies with reproducible experiments",
    python_requires=">=3.9",
    py_modules=[
        "base",
        "env",
        "models",
        "pg",
        "pl",
        "visualize",
        "experiments",
        "ablation",
    ],
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.23",
        "matplotlib>=3.6",
        "seaborn>=0.12",
    ],
    extras_require={
        "notebook": [
            "jupyter>=1.0",
            "ipykernel>=6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "recommender-visualize=visualize:main",
            "recommender-experiments=experiments:main",
            "recommender-ablation=ablation:main",
        ],
    },
)
