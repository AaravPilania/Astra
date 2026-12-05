"""
Astra: Production-grade drift and regression detection for LLM applications.
"""

__version__ = "0.1.0"

from astra.sdk.client import AstraClient
from astra.sdk.decorators import monitor

__all__ = ["AstraClient", "monitor", "__version__"]
