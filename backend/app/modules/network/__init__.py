"""Public network-module API for Cerebrus."""

from .sensor import analyse, collect_connections

__all__ = ["analyse", "collect_connections"]
