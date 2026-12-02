"""Agregadores: un archivo por método. Para añadir uno, registradlo en ``build_aggregator``."""

from fl.aggregators.base import Aggregator
from fl.aggregators.fedavg import FedAvg
from fl.aggregators.lda_robusto import LDARobusto
from fl.aggregators.rda_bajo_rango import RDABajoRango
from fl.aggregators.rda_logistica import RDALogistica
from fl.aggregators.rda_robusto import RDARobusto
from fl.aggregators.scaffold import Scaffold
from fl.utils import Config


__all__ = ["Aggregator", "FedAvg", "LDARobusto", "RDABajoRango", "RDALogistica", "RDARobusto", "Scaffold", "build_aggregator"]


def build_aggregator(cfg: Config) -> Aggregator:
    """Crea el agregador indicado en ``cfg.aggregator`` (sección ``server`` de la configuración)."""
    if cfg.aggregator == "fedavg":
        return FedAvg()
    if cfg.aggregator == "scaffold":
        # En la configuración del servidor no se tiene acceso a n_clients
        # Este parámetro será sobreescrito en el script del `Server`
        return Scaffold(n_clients=10)
    if cfg.aggregator == "lda_robusto":
        return LDARobusto(cfg.get("contraccion", 0.01), cfg.get("umbral_coherencia", 0.5), cfg.get("minimo_clase", 5))
    if cfg.aggregator == "rda_robusto":
        return RDARobusto(cfg.get("contraccion", 0.01), cfg.get("umbral_coherencia", 0.5), cfg.get("minimo_clase", 5),
                          cfg.get("mezcla", 0.25), cfg.get("fijar_con", 30))
    if cfg.aggregator == "rda_bajo_rango":
        return RDABajoRango(cfg.get("contraccion", 0.01), cfg.get("umbral_coherencia", 0.5), cfg.get("minimo_clase", 5),
                            cfg.get("mezcla", 0.1), cfg.get("fijar_con", 30), cfg.rounds)
    if cfg.aggregator == "rda_logistica":
        return RDALogistica(cfg.get("contraccion", 0.01), cfg.get("umbral_coherencia", 0.5), cfg.get("minimo_clase", 5),
                            cfg.get("mezcla", 0.1), cfg.get("fijar_con", 30), cfg.rounds,
                            desde=cfg.get("lr_desde", 2), cada=cfg.get("lr_cada", 3),
                            muestras=cfg.get("lr_muestras", 100), muestras_final=cfg.get("lr_muestras_final", 300),
                            iteraciones=cfg.get("lr_iteraciones", 15), iteraciones_final=cfg.get("lr_iteraciones_final", 60),
                            wd=cfg.get("lr_wd", 1e-3), mu=cfg.get("lr_mu", 0.003),
                            temperatura=cfg.get("lr_temperatura", 2.0), peso=cfg.get("lr_peso", 0.5),
                            dispersiones=cfg.get("dispersiones", 40), formas_en_rondas=cfg.get("lr_formas", True),
                            promediar=cfg.get("lr_promediar", True), sin_prior=cfg.get("lr_sin_prior", 1.0),
                            pocos=cfg.get("ajuste_pocos", 1.0))
    raise ValueError(f"Agregador desconocido: {cfg.aggregator!r}")
