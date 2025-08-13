from setuptools import setup, find_packages

setup(
    name="cheetah",
    version="0.2.0",
    packages=find_packages(),
    install_requires=[],
    extras_require={
        "test": [
            "pytest>=7.0",
        ],
        "dev": [
            "pytest>=7.0",
        ],
        "docs": [
            "mkdocs>=1.5",
            "mkdocs-material>=9.5",
            "mkdocstrings[python]>=0.24",
        ],
    },
    author="Aniruddha Nrusimha & William Brandon",
    author_email="anin@csail.mit.edu",
    description="CUDA metaprogramming in Python",
)
