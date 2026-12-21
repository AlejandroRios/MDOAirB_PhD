"""Exceções do framework.

Substituem chamadas a exit() dentro do cálculo, que encerravam o processo
(ou eram engolidas por `except:` genéricos sem deixar rastro).
"""


class MDOAirBError(Exception):
    """Erro base do framework."""


class NetworkOptimizationError(MDOAirBError):
    """O MILP da rede não terminou com status 'Optimal'."""
