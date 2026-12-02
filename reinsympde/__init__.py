"""ReinSymPDE: free-form PDE discovery combining reinforcement-learning term selection
with a pre-trained transformer-based symbolic regression model."""

from reinsympde.api import DATASETS, GENERIC_1D, DiscoveryResult, discover

__all__ = ["DATASETS", "GENERIC_1D", "DiscoveryResult", "discover"]
__version__ = "1.0.0"
