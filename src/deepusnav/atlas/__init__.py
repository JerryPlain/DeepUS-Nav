"""Ways of putting a population atlas into a navigation system, and how to score them.

One module per concern: `integrations` defines *what each method is* -- its cost, what it
consumes, where it comes from -- and `scoring` runs any subset of them over the same
counterfactual fans with the same metric.

The split exists because the two drift apart otherwise. `scripts/atlas/` holds one entry
point per method so that a reader can open the file named after the method they care
about; if each of those files also carried its own fan loop and its own bootstrap, a
difference between two of them would stop being a difference between integrations.
"""
from .integrations import INTEGRATIONS, Integration, method_costs

__all__ = ["INTEGRATIONS", "Integration", "method_costs"]
