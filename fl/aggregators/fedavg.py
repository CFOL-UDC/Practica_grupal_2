"""FedAvg (McMahan et al., 2017): media ponderada por el nº de ejemplos de cada cliente."""

from __future__ import annotations

from fl.aggregators.base import Aggregator
from fl.clients import ClientUpdate
from fl.models import StateDict

import torch


def weighted_average(state_dicts: list[StateDict], weights: list[float]) -> StateDict:
    """Devuelve, para cada tensor, ``sum_k weights[k] * state_dicts[k]``.

    La usan FedAvg (pesos ``n_k / n``) y SCAFFOLD (pesos ``1 / |C_t|``).
    - Conserva las claves, su orden y el ``dtype`` de cada tensor.
    - Los tensores enteros (p. ej. ``num_batches_tracked`` de BatchNorm) no pueden quedar
      como float: redondea la media y vuelve al tipo original.
    """
    aggregated: StateDict = {}
    for key, reference in state_dicts[0].items():
        # Se acumula en float64 para no perder precisión al sumar muchos clientes.
        avg = torch.zeros_like(reference, dtype=torch.float64)
        for w, sd in zip(weights, state_dicts):
            avg += w * sd[key].to(torch.float64)
        if reference.dtype.is_floating_point:
            aggregated[key] = avg.to(reference.dtype)
        else:
            aggregated[key] = avg.round().to(reference.dtype)
    return aggregated


class FedAvg(Aggregator):
    def aggregate(self, updates: list[ClientUpdate]) -> StateDict:
        """Devuelve, para cada tensor, ``sum_k (n_k / n) * w_k`` con ``n = sum_k n_k``."""
        if not updates:
            raise ValueError("FedAvg necesita al menos una actualización")
        n_total = sum(u.n_samples for u in updates)
        if n_total <= 0:
            raise ValueError("FedAvg: los clientes de la ronda no tienen ejemplos")
        weights = [u.n_samples / n_total for u in updates]
        return weighted_average([u.state_dict for u in updates], weights)