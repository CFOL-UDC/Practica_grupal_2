"""Modelos del reto: reciben un embedding de 384 números y devuelven 100 logits.

Aquí se añaden los modelos, que se eligen con ``model.name`` en ``configs/reto.yaml`` (igual que
``build_model`` en ``fl/models.py``). El evaluador reconstruye el modelo final con esta función.
"""

from __future__ import annotations

import torch
from torch import nn

from fl.reto_pares import aplicar_pares
from fl.reto_ridge import caracteristicas, mapa_fourier
from fl.utils import Config

IN_FEATURES, N_CLASSES = 384, 100


def build_reto_model(cfg: Config) -> nn.Module:
    """Crea el modelo indicado en la sección ``model`` de la configuración."""
    if cfg.name == "linear":
        return nn.Linear(IN_FEATURES, N_CLASSES)
    if cfg.name == "mlp":
        # ~97 000 parámetros: en float32 no cabe en el presupuesto de subida (hace falta comprimir)
        return nn.Sequential(nn.Linear(IN_FEATURES, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, N_CLASSES))
    if cfg.name == "rda":
        return ModeloRDA(IN_FEATURES, N_CLASSES, cfg.get("direcciones", 160))
    if cfg.name == "rda2":
        return ModeloRDABajoRango(IN_FEATURES, N_CLASSES, cfg.get("rango", 128))
    if cfg.name == "rda_ridge":
        return ModeloRidge(IN_FEATURES, N_CLASSES, cfg.get("rango", 128))
    if cfg.name == "rda_pares":
        return ModeloRDAPares(IN_FEATURES, N_CLASSES, cfg.get("rango", 128))
    if cfg.name == "rda2lr":
        return ModeloRDALogistica(IN_FEATURES, N_CLASSES, cfg.get("rango", 128))
    raise ValueError(f"Modelo desconocido: {cfg.name!r}")


class ModeloRDA(nn.Module):
    '''LDA (parte lineal) + una correccion cuadratica por clase en unas pocas direcciones'''

    def __init__(self, dim, n_clases, direcciones):
        super().__init__()

        # La parte lineal: es el LDA de siempre (mismos nombres que nn.Linear)
        self.weight = nn.Parameter(torch.zeros(n_clases, dim))
        self.bias = nn.Parameter(torch.zeros(n_clases))

        # La correccion: la calcula el servidor, no se entrena (por eso son buffers)
        self.register_buffer("proyeccion", torch.zeros(direcciones, dim))  # las direcciones
        self.register_buffer("centros", torch.zeros(n_clases, direcciones))  # media de cada clase en ellas
        self.register_buffer("curvatura", torch.zeros(n_clases, direcciones, direcciones))  # forma de cada clase

    def forward(self, x):
        lineal = x @ self.weight.T + self.bias

        # Distancia de x al centro de cada clase en las direcciones, con la forma de esa clase
        u = x @ self.proyeccion.T
        d = u.unsqueeze(1) - self.centros.unsqueeze(0)
        cuadratica = torch.einsum("ncj,cjk,nck->nc", d, self.curvatura, d)

        return lineal - 0.5 * cuadratica



class ModeloRDABajoRango(nn.Module):
    '''LDA (parte lineal) + una correccion cuadratica por clase en sus propias direcciones'''

    def __init__(self, dim, n_clases, rango):
        super().__init__()

        # La parte lineal: el LDA de siempre
        self.weight = nn.Parameter(torch.zeros(n_clases, dim))
        self.bias = nn.Parameter(torch.zeros(n_clases))

        # Lo calcula el servidor (buffers, no se entrenan)
        self.register_buffer("blanqueo", torch.zeros(dim, dim))  # lo necesitan los clientes
        self.register_buffer("centros", torch.zeros(n_clases, dim))  # media de cada clase
        self.register_buffer("vectores", torch.zeros(n_clases, rango, dim))  # direcciones propias de cada clase
        self.register_buffer("valores", torch.zeros(n_clases, rango))  # cuanto pesa cada una

    def forward(self, x):
        lineal = x @ self.weight.T + self.bias

        # Lo lejos que esta x del centro de cada clase en sus direcciones propias
        proyectado = torch.einsum("nd,crd->ncr", x, self.vectores)
        centro = torch.einsum("cd,crd->cr", self.centros, self.vectores)
        cuadratica = ((proyectado - centro) ** 2 * self.valores).sum(2)

        return lineal - 0.5 * cuadratica



class ModeloRDALogistica(ModeloRDABajoRango):
    '''El RDA de bajo rango (v4) mezclado con una regresion logistica (v5)'''

    def __init__(self, dim, n_clases, rango):
        super().__init__(dim, n_clases, rango)

        # La logistica: la entrena el servidor (DANE) y los clientes calculan su gradiente con ella
        self.register_buffer("lr_pesos", torch.zeros(n_clases, dim + 1))  # la ultima columna es el sesgo
        self.register_buffer("lr_centro", torch.zeros(dim))  # estandarizacion de la entrada
        self.register_buffer("lr_escala", torch.ones(dim))
        self.register_buffer("lr_mezcla", torch.tensor([0.0, 1.0]))  # [peso de la logistica, temperatura del RDA]
        self.register_buffer("pedir_dispersion", torch.ones(1))  # 1: los clientes nuevos mandan su dispersion

    def forward(self, x):
        rda = super().forward(x)
        peso, temperatura = self.lr_mezcla[0], self.lr_mezcla[1]
        if peso <= 0:
            return rda

        z = (x - self.lr_centro) / self.lr_escala
        logistica = z @ self.lr_pesos[:, :-1].T + self.lr_pesos[:, -1]
        return (1 - peso) * torch.log_softmax(rda / temperatura, 1) + peso * torch.log_softmax(logistica, 1)

class ModeloRDAPares(ModeloRDALogistica):
    """RDA y logística con discriminantes entre las clases más probables."""

    def __init__(self, dim, n_clases, rango):
        super().__init__(dim, n_clases, rango)
        self.register_buffer("pesos_pares", torch.empty(0, n_clases, dim + 1))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        nombre = prefix + "pesos_pares"
        if nombre in state_dict:
            self.pesos_pares = torch.empty_like(state_dict[nombre])
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x):
        base = super().forward(x)
        if not self.pesos_pares.numel():
            return base
        return aplicar_pares(x, base, self.pesos_pares)

class ModeloRidge(ModeloRDAPares):
    """Conserva el RDA por pares y combina sus puntuaciones con el ridge federado."""

    def __init__(self, dim, n_clases, rango):
        super().__init__(dim, n_clases, rango)
        frecuencias, fases = mapa_fourier(dim, 96)
        self.register_buffer("ridge_frecuencias", frecuencias)
        self.register_buffer("ridge_fases", fases)
        self.register_buffer("ridge_pesos", torch.zeros(dim + len(fases), n_clases))
        self.register_buffer("ridge_sesgo", torch.zeros(n_clases))
        self.register_buffer("ridge_prior", torch.zeros(n_clases))
        self.register_buffer("ridge_n_clase", torch.zeros(n_clases))
        self.register_buffer("ridge_n_formas", torch.zeros(n_clases))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Los estados anteriores se pueden cargar con la calibración desactivada.
        state_dict.setdefault(prefix + "ridge_n_clase", torch.zeros_like(self.ridge_n_clase))
        state_dict.setdefault(prefix + "ridge_n_formas", torch.zeros_like(self.ridge_n_formas))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x):
        rda = ModeloRDABajoRango.forward(self, x)
        peso, temperatura = self.lr_mezcla
        base = rda
        if peso > 0:
            z = (x - self.lr_centro) / self.lr_escala
            logits = z @ self.lr_pesos[:, :-1].T + self.lr_pesos[:, -1]
            rda = torch.log_softmax(rda / temperatura, 1)
            logistica = torch.log_softmax(logits, 1)
            base = (1 - peso) * rda + peso * logistica

        vistas = self.ridge_prior > 0
        if vistas.sum() >= 2:
            z = caracteristicas(x, self.ridge_frecuencias, self.ridge_fases)
            # Atenuar el efecto de la frecuencia de clase en los clientes seleccionados.
            prior = self.ridge_prior[vistas]
            ridge = (z @ self.ridge_pesos[:, vistas] + self.ridge_sesgo[vistas] - prior) / prior.pow(.8)
            ridge = (ridge - ridge.mean(1, keepdim=True)) / ridge.std(1, keepdim=True).clamp_min(1e-5)
            base[:, vistas] += 0. * base.std(1, keepdim=True) * ridge  # v12: el ridge no aporta (peso 0)

        if not self.pesos_pares.numel():
            return base
        temperatura_rivales = 1.
        if peso > 0 and self.ridge_n_clase.any():
            # Con menos ejemplos sosteniendo la forma de una clase, pesa más la logística.
            n = self.ridge_n_clase.clamp_min(10)
            cobertura = self.ridge_n_formas / n
            frecuencia = n.log()
            sesgo = self.weight.shape[1] / (2 * n)
            base += .18 * (cobertura.mean() - cobertura) * (logistica - rda)
            base -= 1.0 * (frecuencia - frecuencia.mean())  # más corrección de la frecuencia de clase que ve el servidor
            base += .5 * (sesgo - sesgo.mean())  # v19: vuelve a .5 (como la v12-v14) con la temperatura 1.5
            temperatura_rivales = .75
        return aplicar_pares(x, base, self.pesos_pares, temperatura_rivales)
