"""
SCAFFOLD (Karimireddy et al., 2020): cliente que corrige la dirección de su gradiente con (c - c^k).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import Dataset

from fl.clients.base import Client, ClientUpdate
from fl.models import StateDict


@dataclass
class ScaffoldUpdate(ClientUpdate):
    """
    `ClientUpdate` más el cambio de la variable de control local: `c_+^k - c^k`.
    """

    delta_c: StateDict = field(default_factory=dict)


class ScaffoldClient(Client):
    """
    Entrena con `w^k = w^k - eta_l (g_b^k + c - c^k)` y actualiza su variable de control `c^k`.
    """

    def __init__(self, cid: int, dataset: Dataset, **kwargs):
        super().__init__(cid, dataset, **kwargs)
        self.c_k: StateDict = {} # Inicializar vacío = ceros hasta que el cliente participa por primera vez
        self.correccion: StateDict = {}  # c - c^k de la ronda actual

    def loss(self, model: nn.Module, global_model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss_original = super().loss(model, global_model, x, y)

        # Corrección de la dirección de actualización del gradiente:
        # w - eta_l (g + c - c^k) 
        lineal = sum((p * self.correccion[name]).sum() for name, p in model.named_parameters())
        return loss_original + (lineal - lineal.detach())

    def local_train(self, global_model: nn.Module, c_global: StateDict | None = None) -> ScaffoldUpdate:
        """``c_global`` es la variable de control global que envía el servidor en cada ronda."""
        c_global = c_global or {}
        w = {name: p.detach() for name, p in global_model.named_parameters()}
        c = {name: c_global.get(name, torch.zeros_like(p)) for name, p in w.items()}
        c_k = {name: self.c_k.get(name, torch.zeros_like(p)) for name, p in w.items()}
        self.correccion = {name: c[name] - c_k[name] for name in w}

        # El entrenamiento de siempre.
        update = super().local_train(global_model)

        # Actualización del vector de dirección de actualización del cliente.
        # c_+^k = c^k - c + (w - w^k) / (K eta_l), con K como el total de pasos locales dados.
        # pasos/actualizaciones: Por cada epoch se llevan a cabo `B` actualizaciones, siendo B el número de batches.
        pasos = self.local_epochs * math.ceil(self.n_samples / self.batch_size)
        if pasos > 0:
            c_plus = {
                name: c_k[name] - c[name] + (w[name] - update.state_dict[name]) / (pasos * self.lr)
                for name in w
            }
        else:  # cliente sin datos: no ha entrenado y su variable de control no cambia
            c_plus = c_k

        delta_c = {name: c_plus[name] - c_k[name] for name in w}
        self.c_k = c_plus  # paso 8 del coordinador: c^k = c_+^k

        return ScaffoldUpdate(
            cid=update.cid,
            state_dict=update.state_dict,
            n_samples=update.n_samples,
            metrics=update.metrics,
            delta_c=delta_c,
        )
