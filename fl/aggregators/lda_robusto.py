"""Agregador del reto: calcula un LDA con los estadísticos de los clientes y descarta a los atacantes."""

import torch

from fl.aggregators.base import Aggregator
from fl.clients import ClientUpdate
from fl.models import StateDict


class LDARobusto(Aggregator):
    '''Guarda los estadisticos de cada cliente (por cid) y cada ronda recalcula el LDA con todos'''

    def __init__(self, contraccion=0.01, umbral=0.5, minimo=5):
        self.contraccion = contraccion  # regularizacion de la covarianza
        self.umbral = umbral  # fraccion minima de clases coherentes para fiarnos de un cliente
        self.minimo = minimo  # el mismo que en los clientes
        self.max_z = 3.0  # distancia maxima (normalizada) a la media de su clase; sin ataques no pasa de 2.5

        self.global_state = {}
        self.estadisticos = {}  # cid -> estadisticos ya comprobados
        self.validas = {}  # cid -> clases de ese cliente que pasan la coherencia
        self.z = {}
        self.descartados = set()  # envios manipulados (para siempre)
        self.sospechosos = set()  # etiquetas incoherentes (se recalcula cada ronda)
        self.permutaciones = {}  # v5: cid -> {etiqueta del cliente: etiqueta real} si sus etiquetas estaban permutadas
        self.formas = {}  # (lo usa RDABajoRango; se declara aqui para poder reetiquetarlas)


    def comprobar(self, update: ClientUpdate):
        '''Devuelve los estadisticos corregidos o None si el envio esta manipulado'''

        try:
            e = {k: v.double() for k, v in update.state_dict.items()}
            
            # Si algun valor es NaN o infinito, el envio esta roto o manipulado
            for v in e.values():
                if not torch.isfinite(v).all():
                    return None

            # control era 1: si vale k es que han multiplicado todo por k (k = -1 si esta invertido)
            k = e["control"].flatten()[0]
            if k.abs() < 1e-6:
                return None

            # Las cuentas tienen que ser enteros positivos que sumen n_samples
            cuentas = e["cuentas"] / k
            if (cuentas - cuentas.round()).abs().max() > 1e-3 or cuentas.min() < -1e-3:
                return None
            cuentas = cuentas.round()
            if int(cuentas.sum()) != update.n_samples:
                return None
            
            # Tiene que haber una fila de sumas (v5: de medias) por cada clase con al menos 'minimo' ejemplos
            presentes = cuentas >= self.minimo
            filas = e["medias"] if "medias" in e else e["sumas"]
            if filas.shape[0] != int(presentes.sum()):
                return None

            # v5: la dispersion solo la mandan los primeros clientes (cuando el servidor la pide)
            dispersion = None
            if "dispersion" in e:
                dispersion = self.comprobar_dispersion(e, k)  # v14: si no cuadra, solo se pierde la dispersion

            sumas = torch.zeros(len(cuentas), filas.shape[1], dtype=torch.float64)
            if "medias" in e:  # cada tensor se corrige por separado (el factor k no se multiplica)
                sumas[presentes] = e["medias"] / k * cuentas[presentes].unsqueeze(1)
            else:
                sumas[presentes] = e["sumas"] / k

        except (KeyError, RuntimeError, IndexError, ValueError):
            return None

        return {"cuentas": cuentas * presentes, "sumas": sumas, "dispersion": dispersion, "n": update.n_samples}


    def comprobar_dispersion(self, e, k):
        '''La dispersion corregida, o None si el int8 esta manipulado (v14: el cliente no se descarta por eso;
        sus cuentas y medias, que viajan en float, ya se han comprobado y se usan igual)'''

        # El codec cuantiza cada fila con su maximo: en cada fila del triangulo solo ese valor llega a 127.
        # Si hay muchos en el tope, han exagerado el int8 y se ha recortado (no se puede deshacer)
        filas, columnas = torch.triu_indices(len(e["escala"]), len(e["escala"]))
        enteros = e["dispersion"][filas, columnas] / e["escala"][filas].abs().clamp(min=1e-30)
        if int((enteros.abs() > 126.5).sum()) > 2 * len(e["escala"]):
            return None

        # La diagonal del int8 tiene que coincidir con la que viaja en float32
        dispersion = e["dispersion"] / k
        diagonal = e["diagonal"] / k
        error_cuantizacion = (e["escala"] / k).abs() * 0.51
        if (torch.diagonal(dispersion) - diagonal).abs().gt(error_cuantizacion + 1e-6).any():
            # v5: si tambien han invertido los int8, el producto int8 * escala no cambio de signo
            dispersion = -dispersion
            if (torch.diagonal(dispersion) - diagonal).abs().gt(error_cuantizacion + 1e-6).any():
                return None

        # Una dispersion no puede tener autovalores negativos
        autovalores = torch.linalg.eigvalsh(dispersion)
        if autovalores.min() < -0.01 * autovalores.max().clamp(min=1e-12):
            return None
        return dispersion


    # Lo que aporta cada cliente quitando las clases que no han pasado la coherencia
    def cuentas(self, cid):
        return self.estadisticos[cid]["cuentas"] * self.validas[cid]

    def sumas(self, cid):
        return self.estadisticos[cid]["sumas"] * self.validas[cid].unsqueeze(1)


    def coherencia(self, fiables, precision):
        '''Para cada cliente, fraccion de sus ejemplos cuya clase cuadra con la del resto de clientes'''

        # Sumas y cuentas de cada clase con todos los clientes fiables        
        sumas = sum(self.sumas(c) for c in fiables)
        cuentas = sum(self.cuentas(c) for c in fiables)

        # Con blanqueo la distancia normal es la de Mahalanobis
        blanqueo = torch.linalg.cholesky(precision)
        # precision -> inversa covarianza -> inversa dispersion global
        puntos = {}

        for cid, e in self.estadisticos.items(): # cliente y estadísticos

            # Medias de referencia: las del resto de clientes (le quitamos lo suyo)
            if cid in fiables:
                ref_sumas = sumas - self.sumas(cid)
                ref_cuentas = cuentas - self.cuentas(cid)
            else:
                ref_sumas = sumas
                ref_cuentas = cuentas

            hay_ref = ref_cuentas >= self.minimo # clases que el resto tiene con al menos mínimo ejemplos
            clases = torch.nonzero((e["cuentas"] > 0) & hay_ref).flatten() # las clases que tiene el cliente que se pueden juzgar

            # Si no hay con que comparar, nos fiamos
            if len(clases) == 0:
                puntos[cid] = 1.0
                continue 

            ref = ref_sumas[hay_ref] / ref_cuentas[hay_ref].unsqueeze(1) # medias de referencia
            suyas = e["sumas"][clases] / e["cuentas"][clases].unsqueeze(1) # medias del cliente
            dist = torch.cdist(suyas @ blanqueo, ref @ blanqueo) ** 2 # lo lejos que está cada media del cliente de cada media de referencia

            # 1. Cada media suya tiene que estar mas cerca de su clase que de cualquier otra
            indice_ref = torch.nonzero(hay_ref).flatten()
            mas_cercana = indice_ref[dist.argmin(1)] == clases

            # 2. Y a la distancia normal por azar: unas d * (1/n + 1/N) -> si está cerca de verdad
            propia = dist[torch.arange(len(clases)), torch.searchsorted(indice_ref, clases)] # distancia a su clase
            esperada = precision.shape[0] * (1 / e["cuentas"][clases] + 1 / ref_cuentas[clases]) # distancia normal por azar
            self.z[cid] = propia / esperada

            aciertos = mas_cercana & (self.z[cid] < self.max_z)

            # Las clases que fallan no se usan aunque el cliente sea fiable
            self.validas[cid] = torch.ones(len(e["cuentas"]), dtype=torch.bool)
            self.validas[cid][clases] = aciertos

            pesos = e["cuentas"][clases]
            puntos[cid] = float((aciertos.double() * pesos).sum() / pesos.sum())

        return puntos


    def lda(self, fiables):
        '''Calcula el LDA con los clientes fiables: pesos, sesgo y la inversa de la covarianza'''

        sumas = sum(self.sumas(c) for c in fiables)
        cuentas = sum(self.cuentas(c) for c in fiables)
        medias = sumas / cuentas.clamp(min=1).unsqueeze(1)

        # Covarianza comun = dispersion dentro de cada cliente + lo que se separan
        # las medias de cada cliente de la media global de la clase.
        # v5: si no todos han mandado su dispersion, se estima con los que si (escalada a todos)
        n = sum(self.estadisticos[c]["n"] for c in fiables)
        con_dispersion = [c for c in fiables if self.estadisticos[c]["dispersion"] is not None]
        if not con_dispersion:  # (no deberia pasar: los primeros clientes siempre la mandan)
            con_dispersion = [c for c, e in self.estadisticos.items() if e["dispersion"] is not None]
        n_dispersion = sum(self.estadisticos[c]["n"] for c in con_dispersion)
        dispersion = sum(self.estadisticos[c]["n"] * self.estadisticos[c]["dispersion"] for c in con_dispersion)
        dispersion = dispersion * (n / n_dispersion)
        for c in fiables:
            dif = self.sumas(c) / self.cuentas(c).clamp(min=1).unsqueeze(1) - medias
            dispersion = dispersion + (dif * self.cuentas(c).unsqueeze(1)).T @ dif

        covarianza = dispersion / n

        # Regularizamos (shrinkage)
        d = covarianza.shape[0]
        identidad = torch.eye(d, dtype=torch.float64)
        varianza_media = (torch.trace(covarianza) / d).clamp_min(1e-8)
        covarianza = covarianza + self.contraccion * varianza_media * identidad
        _, fallo = torch.linalg.cholesky_ex(covarianza)
        if fallo:
            # La cuantización puede llevar autovalores pequeños por debajo de cero.
            minimo = torch.linalg.eigvalsh(covarianza)[0]
            covarianza = covarianza + (-minimo + .001 * varianza_media) * identidad
        precision = torch.linalg.inv(covarianza)

        pesos = medias @ precision
        sesgo = -0.5 * (pesos * medias).sum(1)

        # Las clases que no ha mandado nadie no se predicen nunca
        sesgo[cuentas == 0] = -1e9

        return pesos, sesgo, precision


    def aggregate(self, updates: list[ClientUpdate]) -> StateDict:

        # 1. Comprobamos lo que llega y lo guardamos
        for u in updates:
            if u.cid in self.descartados:
                continue

            e = self.comprobar(u)
            if e is None:
                self.descartados.add(u.cid)
                self.estadisticos.pop(u.cid, None)
            else:
                self.estadisticos[u.cid] = e
                self.validas[u.cid] = torch.ones(len(e["cuentas"]), dtype=torch.bool)

        # La traza de la dispersion es parecida en todos los clientes: si se aleja mucho
        # de la mediana es que la han tocado
        trazas = {c: float(torch.trace(e["dispersion"])) for c, e in self.estadisticos.items() if e["dispersion"] is not None}
        if len(trazas) >= 5:
            mediana = torch.tensor(list(trazas.values())).median()
            for c, t in trazas.items():
                if t < mediana / 3 or t > mediana * 3:
                    self.descartados.add(c)
                    self.estadisticos.pop(c)

        fiables = list(self.estadisticos)
        if not any(e["dispersion"] is not None for e in self.estadisticos.values()):
            return self.global_state

        # 2. Quitamos a los que tienen etiquetas incoherentes. Repetimos porque al
        # principio las medias de referencia tambien incluyen a los atacantes
        for _ in range(3):
            _, _, precision = self.lda(fiables)
            puntos = self.coherencia(fiables, precision)
            nuevos = [c for c in self.estadisticos if puntos[c] >= self.umbral]
            if not nuevos or set(nuevos) == set(fiables):
                break
            fiables = nuevos

        self.sospechosos = set(self.estadisticos) - set(fiables)

        # v5: un cliente con las etiquetas permutadas tiene las medias de cada clase en el sitio de
        # otra. Si cada una cae donde la de una clase distinta (una permutacion), se reetiqueta y sus
        # datos vuelven a contar (la dispersion no depende de los nombres de las etiquetas)
        if self.sospechosos:
            _, _, precision = self.lda(fiables)
            cambiados = [c for c in sorted(self.sospechosos) if self.reetiquetar(c, fiables, precision)]
            if cambiados:
                todos = fiables + cambiados
                _, _, precision = self.lda(todos)
                puntos = self.coherencia(todos, precision)
                fiables = [c for c in todos if puntos[c] >= self.umbral] or fiables
                self.sospechosos = set(self.estadisticos) - set(fiables)

        # 3. LDA con los fiables y lo metemos en el modelo lineal
        pesos, sesgo, _ = self.lda(fiables)
        if not (torch.isfinite(pesos).all() and torch.isfinite(sesgo).all()):
            return self.global_state

        nuevo = {k: v.clone() for k, v in self.global_state.items()}
        nuevo["weight"] = pesos.to(nuevo["weight"].dtype)
        nuevo["bias"] = sesgo.to(nuevo["bias"].dtype)

        return nuevo


    def reetiquetar(self, cid, fiables, precision):
        '''Si las medias de las clases del cliente son las de otras clases (una permutacion), las reetiqueta'''

        e = self.estadisticos[cid]
        referencia = [c for c in fiables if c != cid]
        if not referencia:
            return False
        sumas = sum(self.sumas(c) for c in referencia)
        cuentas = sum(self.cuentas(c) for c in referencia)
        hay_ref = cuentas >= self.minimo
        clases = torch.nonzero(e["cuentas"] > 0).flatten()
        if len(clases) == 0 or not bool(hay_ref.any()):
            return False

        # La clase de referencia mas cercana a cada media del cliente (Mahalanobis, como en la coherencia)
        blanqueo = torch.linalg.cholesky(precision)
        ref = sumas[hay_ref] / cuentas[hay_ref].unsqueeze(1)
        suyas = e["sumas"][clases] / e["cuentas"][clases].unsqueeze(1)
        dist = torch.cdist(suyas @ blanqueo, ref @ blanqueo) ** 2
        mejor, posicion = dist.min(1)
        destino = torch.nonzero(hay_ref).flatten()[posicion]
        esperada = precision.shape[0] * (1 / e["cuentas"][clases] + 1 / cuentas[destino])
        cerca = mejor / esperada < self.max_z

        # Tiene que explicar casi todos sus ejemplos y ser una permutacion (dos clases suyas no pueden ir a la misma)
        pesos = e["cuentas"][clases]
        if float((pesos * cerca).sum() / pesos.sum()) < 0.8:
            return False
        if len(set(destino[cerca].tolist())) != int(cerca.sum()):
            return False
        if bool((destino[cerca] == clases[cerca]).all()):
            return False  # no estaban permutadas: es otra cosa

        nuevas_sumas = torch.zeros_like(e["sumas"])
        nuevas_cuentas = torch.zeros_like(e["cuentas"])
        nuevas_sumas[destino[cerca]] = e["sumas"][clases[cerca]]
        nuevas_cuentas[destino[cerca]] = e["cuentas"][clases[cerca]]
        e["sumas"], e["cuentas"] = nuevas_sumas, nuevas_cuentas
        self.validas[cid] = torch.ones(len(nuevas_cuentas), dtype=torch.bool)

        permutacion = dict(zip(clases[cerca].tolist(), destino[cerca].tolist()))
        self.permutaciones[cid] = permutacion
        if cid in self.formas:
            self.formas[cid] = {permutacion[c]: v for c, v in self.formas[cid].items() if c in permutacion}
        return True


    def resumen(self):
        return f"| descartados {sorted(self.descartados)} | sospechosos {sorted(self.sospechosos)} | reetiquetados {sorted(self.permutaciones)}"
