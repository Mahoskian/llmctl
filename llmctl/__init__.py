"""Launch and inspect local llama.cpp model servers."""

from importlib.metadata import version

# Read from the installed package, so pyproject.toml stays the one place it is set.
__version__ = version("llmctl")
