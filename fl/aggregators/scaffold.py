"""SCAFFOLD (Karimireddy et al., 2020): FedAvg con variables de control que corrigen el client drift.

Pseudocódigo del Tema 5 (diapositivas 61-63). Este archivo es la parte del coordinador; la del
participante está en ``fl/clients/scaffold_client.py``.
"""

from __future__ import annotations

import torch

from fl.aggregators.base import Aggregator
from fl.aggregators.fedavg import weighted_average
from fl.clients import ClientUpdate
from fl.models import StateDict


class Scaffold(Aggregator):
    """
    Agrega los pesos locales y actualiza la variable de control global `c`.
    """

    def __init__(self, n_clients: int):
        self.n_clients = n_clients  # K: Total de clientes de la federación
        self.c: StateDict = {} # El servidor la inicializa a ceros con la forma del modelo

    def aggregate(self, updates: list[ClientUpdate]) -> StateDict:
        if not updates:
            raise ValueError("SCAFFOLD necesita al menos una actualización")
        if not all(hasattr(u, "delta_c") for u in updates):
            raise TypeError("SCAFFOLD necesita clientes ScaffoldClient (actualizaciones con delta_c)")

        uniform = [1 / len(updates) for _ in range(len(updates))] # A diferencia de FedAvg, no pondera por n_k:

        # Actualización de los pesos del modelo global tras las actualizaciones de los clientes:
        new_weights = weighted_average([u.state_dict for u in updates], uniform)

        # Actualización del vector `c` que permite alinear la dirección de actualización
        # clientes hacia la óptima global.
        # delta_c = 1/|C_t| sum_k (c_+^k - c^k)
        delta_c = weighted_average([u.delta_c for u in updates], uniform)

        # c = c + |C_t| / K * delta_c
        fraction = len(updates) / self.n_clients
        self.c = {k: self.c.get(k, torch.zeros_like(d)) + fraction * d for k, d in delta_c.items()}

        return new_weights
