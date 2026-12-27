"""Which files belong to the package. Everything else about it is in pyproject.toml.

They are found here instead of being listed there, so that no new file can be forgotten.
"""
from pathlib import Path

from setuptools import setup

# Not part of a Python package, so they go to <prefix>/share/mergese/. server/config.py looks for them there.
FOLDERS = ("frontend", "data/benchmarks")


def files_below(top: str) -> list:
    """[(folder to install to, [files])] for `top` and all folders in it."""
    folders = [Path(top), *(p for p in Path(top).rglob("*") if p.is_dir())]
    return [(f"share/mergese/{folder.as_posix()}",
             [str(p) for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".")])
            for folder in sorted(folders)]


setup(
    py_modules=sorted(p.stem for p in Path().glob("mergese*.py")),
    data_files=[entry for top in FOLDERS for entry in files_below(top)],
)
