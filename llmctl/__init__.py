"""Launch and inspect local llama.cpp model servers."""

from importlib.metadata import PackageNotFoundError, version

# Read from the installed package, so pyproject.toml stays the one place it is set.
try:
    __version__ = version("llmctl")
except PackageNotFoundError:  # a source tree on sys.path, never installed: still importable
    __version__ = "0+unknown"
