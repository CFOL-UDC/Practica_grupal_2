"""Agregador del reto, versión 5: RDA de bajo rango + una regresión logística corregida con gradientes reales.

El RDA (versión 4) es un modelo generativo: supone que cada clase es una gaussiana. Una regresión
logística entrenada con los datos reales comete errores distintos, y la media de los dos acierta más
que cada uno por separado. Para entrenarla en federado con 20 rondas:

1. Cada pocas rondas, el servidor entrena la logística con ejemplos sintéticos sacados de las
   gaussianas de las clases (lo que ya sabe) y la manda a los clientes (``lr_pesos``).
2. Cada cliente devuelve el gradiente de la pérdida en sus datos reales en ese punto (una suma sobre
   todos sus ejemplos: un estadístico agregado, como las sumas por clase).
3. En la última ronda, el servidor resuelve el problema sintético + la diferencia entre el gradiente
   real y el sintético de cada cliente (un paso de DANE, Shamir et al. 2014): la parte sintética da la
   curvatura y la corrección lineal lo que los datos reales tienen de no gaussiano.
"""

import torch
import torch.nn.functional as F

from fl.aggregators.rda_bajo_rango import RDABajoRango
from fl.clients import ClientUpdate
from fl.models import StateDict


class RDALogistica(RDABajoRango):
    '''RDA de bajo rango (v4) + regresion logistica entrenada con DANE; el modelo final es la mezcla de los dos'''

    def __init__(self, contraccion=0.01, umbral=0.5, minimo=5, mezcla=0.1, clientes_para_fijar=30, rondas=None,
                 desde=2, cada=3, muestras=100, muestras_final=300, iteraciones=15, iteraciones_final=60,
                 wd=1e-3, mu=0.003, temperatura=1.5, peso=0.4, dispersiones=40, formas_en_rondas=True, promediar=True,
                 sin_prior=1.0, pocos=1.0):
        super().__init__(contraccion, umbral, minimo, mezcla, clientes_para_fijar, rondas)
        self.desde = desde  # primera ronda en la que se manda una logistica a los clientes
        self.cada = cada  # cada cuantas rondas se vuelve a entrenar con los sinteticos
        self.muestras = muestras  # ejemplos sinteticos por clase para la logistica de cada ronda
        self.muestras_final = muestras_final  # y para el paso final
        self.iteraciones = iteraciones
        self.iteraciones_final = iteraciones_final
        self.wd = wd  # regularizacion L2 de la logistica
        self.mu = mu  # termino proximal del paso de DANE (cuanto se puede alejar del punto sintetico)
        self.temperatura = temperatura  # el RDA da log-verosimilitudes muy grandes: se suavizan
        self.peso = peso  # peso de la logistica en la mezcla final
        self.dispersiones = dispersiones  # con cuantas dispersiones fiables se deja de pedirla
        self.formas_en_rondas = formas_en_rondas  # sinteticos de cada ronda con la forma de cada clase (si ya la hay)
        self.promediar = promediar  # si un cliente manda varios gradientes, se promedian sus correcciones
        self.sin_prior = sin_prior  # la logistica aprende la frecuencia de cada clase en lo visto; el test esta equilibrado
        self.pocos = pocos  # el RDA infravalora las clases con pocos ejemplos: + pocos * d / (2 n) a su sesgo

        self.pesos = None  # la logistica actual (clases x (dim + 1)), la ultima columna es el sesgo
        self.centro = None  # estandarizacion de las entradas de la logistica (se fija una vez)
        self.escala = None
        self.puntos = []  # las logisticas que se han mandado (los gradientes se calculan en una de ellas)
        self.gradientes = {}  # cid -> [(gradiente real, indice del punto en el que se calculo, cuentas del cliente)]
        self.generador = torch.Generator().manual_seed(2026)
        self.ultimas_formas = None  # las pone RDABajoRango.corregir


    # ------------------------------------------------------------------
    # Comprobaciones del gradiente que sube cada cliente
    # ------------------------------------------------------------------
    def comprobar_gradiente(self, update: ClientUpdate):
        '''Devuelve (gradiente, cuentas) corregidos, None si no trae gradiente o False si esta manipulado'''

        e = update.state_dict
        if "lr_grad" not in e:
            return None
        try:
            for v in e.values():
                if not torch.isfinite(v.double()).all():
                    return False
            k = e["control"].double().flatten()[0]
            if k.abs() < 1e-6:
                return False

            cuentas = e["cuentas"].double() / k
            if (cuentas - cuentas.round()).abs().max() > 1e-3 or cuentas.min() < -1e-3:
                return False
            cuentas = cuentas.round()
            n = float(cuentas.sum())
            if int(n) != update.n_samples:
                return False

            g = e["lr_grad"].double() / k
            escala = (e["lr_grad.escala"].double() / k).abs()
            sesgo = e["lr_grad.sesgo"].double() / k
            if g.shape != (len(cuentas), g.shape[1]) or escala.shape != (len(cuentas),):
                return False

            # La columna del sesgo viaja tambien en float32: tiene que coincidir con la del int8
            # (si tambien han invertido los int8, el producto int8 * escala no cambio de signo)
            if ((g[:, -1] - sesgo).abs() > 0.51 * escala + 1e-6).any():
                g = -g
                if ((g[:, -1] - sesgo).abs() > 0.51 * escala + 1e-6).any():
                    return False

            # Las probabilidades suman 1: cada columna del gradiente suma 0 (salvo el redondeo del int8)
            if (g.sum(0).abs() > 0.51 * escala.sum() + 1e-6).any():
                return False

            # Columna del sesgo: sum_i p_ic - n_c, entre -n_c y n - n_c
            if (sesgo < -cuentas - 1e-3).any() or (sesgo > n - cuentas + 1e-3).any():
                return False

        except (KeyError, RuntimeError, IndexError, ValueError):
            return False

        return g, cuentas


    # ------------------------------------------------------------------
    # Gaussianas de las clases y ejemplos sinteticos
    # ------------------------------------------------------------------
    def gaussianas(self, fiables, con_formas):
        '''Medias y factores (x = media + ruido @ factor) de cada clase con ejemplos'''

        cuentas = sum(self.cuentas(c) for c in fiables)
        sumas = sum(self.sumas(c) for c in fiables)
        medias = sumas / cuentas.clamp(min=1).unsqueeze(1)
        _, _, precision = self.lda(fiables)
        covarianza = torch.linalg.inv(precision)
        comun = torch.linalg.cholesky(covarianza).T  # factor de la forma comun

        factores = comun.unsqueeze(0).repeat(len(cuentas), 1, 1)
        if con_formas and self.blanqueo is not None and self.ultimas_formas is not None:
            con_forma, mezcladas, _ = self.ultimas_formas
            # En el espacio blanqueado la forma de la clase es 'mezcladas'; se vuelve al original
            desblanqueo = torch.linalg.inv(self.blanqueo)
            factores[con_forma] = torch.linalg.cholesky(mezcladas).transpose(1, 2) @ desblanqueo
        return cuentas, medias, factores, covarianza

    def sinteticos(self, cuentas, medias, factores, por_clase):
        '''Ejemplos sinteticos de cada clase con ejemplos (ya estandarizados, con la columna del sesgo)'''

        clases = torch.nonzero(cuentas > 0).flatten()
        d = medias.shape[1]
        ruido = torch.randn(len(clases), por_clase, d, generator=self.generador, dtype=torch.float64)
        x = medias[clases].unsqueeze(1) + ruido @ factores[clases]
        x = x.reshape(-1, d)
        y = clases.repeat_interleave(por_clase)
        pesos = (cuentas[clases] / por_clase).repeat_interleave(por_clase)  # cada clase pesa lo que sus ejemplos
        return self.estandarizar(x).float(), y, pesos.float()

    def estandarizar(self, x):
        z = (x - self.centro) / self.escala
        return torch.cat([z, torch.ones(len(z), 1, dtype=z.dtype)], 1)


    # ------------------------------------------------------------------
    # Logistica
    # ------------------------------------------------------------------
    def resolver(self, x, y, pesos, inicio, n_total, iteraciones, correccion=None, centro=None):
        '''min (1/N) sum_s w_s CE_s + <correccion, W>/N + wd/2 ||W||^2 + mu/2 ||W - centro||^2'''

        W = inicio.clone().float().requires_grad_(True)
        opt = torch.optim.LBFGS([W], lr=1, max_iter=iteraciones, history_size=20, line_search_fn="strong_wolfe")

        def cierre():
            opt.zero_grad()
            perdida = (F.cross_entropy(x @ W.T, y, reduction="none") * pesos).sum() / n_total
            perdida = perdida + self.wd / 2 * (W[:, :-1] ** 2).sum()
            if correccion is not None:
                perdida = perdida + (correccion * W).sum() / n_total + self.mu / 2 * ((W - centro) ** 2).sum()
            perdida.backward()
            return perdida

        opt.step(cierre)
        return W.detach()

    def gradiente_sintetico(self, x, y, W, n_clases):
        '''Gradiente medio de la perdida por clase en los sinteticos: (clases, clases, dim + 1)'''

        with torch.no_grad():
            p = torch.softmax(x @ W.T, 1)
            p[torch.arange(len(y)), y] -= 1
            G = torch.zeros(n_clases, n_clases, x.shape[1])
            for c in torch.unique(y).tolist():
                fila = y == c
                G[c] = p[fila].T @ x[fila] / fila.sum()
        return G


    # ------------------------------------------------------------------
    def aggregate(self, updates: list[ClientUpdate]) -> StateDict:
        # La logistica con la que han calculado los clientes de esta ronda (la del modelo global)
        punto = None
        enviada = self.global_state.get("lr_pesos")
        if self.puntos and enviada is not None and torch.equal(enviada.float(), self.puntos[-1].float()):
            punto = len(self.puntos) - 1

        # 1. Gradientes: si alguno esta manipulado, el cliente se descarta entero
        recibidos = {}
        for u in updates:
            if u.cid in self.descartados:
                continue
            r = self.comprobar_gradiente(u)
            if r is False:
                self.descartados.add(u.cid)
                self.estadisticos.pop(u.cid, None)
                self.formas.pop(u.cid, None)
                self.gradientes.pop(u.cid, None)
            elif r is not None:
                recibidos[u.cid] = r

        # 2. Lo de la version 4 (LDA, formas, correccion cuadratica)
        nuevo = super().aggregate(updates)
        if "lr_pesos" not in nuevo or nuevo is self.global_state:
            return nuevo

        for cid, (g, cuentas) in recibidos.items():
            if cid in self.estadisticos and cid not in self.permutaciones and punto is not None and g.shape == (len(cuentas), self.puntos[punto].shape[1]):
                anteriores = self.gradientes.get(cid, []) if self.promediar else []
                self.gradientes[cid] = anteriores + [(g, punto, cuentas)]

        fiables = [c for c in self.estadisticos if c not in self.sospechosos]
        if len(fiables) == 0:
            return nuevo

        # Cuando hay suficientes dispersiones fiables, los clientes nuevos dejan de mandarla
        if "pedir_dispersion" in nuevo:
            con_dispersion = sum(self.estadisticos[c]["dispersion"] is not None for c in fiables)
            nuevo["pedir_dispersion"] = torch.ones_like(nuevo["pedir_dispersion"]) * float(con_dispersion < self.dispersiones)

        ultima = self.rondas is not None and self.ronda >= self.rondas
        if ultima:
            pesos = self.paso_final(fiables)
            if pesos is not None:
                # Sin la frecuencia de cada clase (el test esta equilibrado) y con el sesgo del RDA corregido
                # para las clases con pocos ejemplos (su media y su forma se estiman peor)
                cuentas = sum(self.cuentas(c) for c in fiables)
                vistas = cuentas > 0
                pesos = pesos.clone()
                pesos[vistas, -1] -= self.sin_prior * torch.log(cuentas[vistas] / cuentas.sum()).to(pesos.dtype)
                ajuste = torch.zeros_like(nuevo["bias"])
                ajuste[vistas] = (self.pocos * len(self.centro) / 2 / cuentas[vistas]).to(ajuste.dtype)
                nuevo["bias"] = nuevo["bias"] + ajuste
                nuevo["lr_pesos"] = pesos.to(nuevo["lr_pesos"].dtype)
                nuevo["lr_mezcla"] = torch.tensor([self.peso, self.temperatura], dtype=nuevo["lr_mezcla"].dtype)
                nuevo["lr_centro"] = self.centro.to(nuevo["lr_centro"].dtype)
                nuevo["lr_escala"] = self.escala.to(nuevo["lr_escala"].dtype)
            return nuevo

        # 3. La logistica que se manda en la ronda siguiente (cada 'cada' rondas se vuelve a entrenar)
        if self.ronda >= self.desde and (self.pesos is None or (self.ronda - self.desde) % self.cada == 0):
            cuentas, medias, factores, covarianza = self.gaussianas(fiables, con_formas=self.formas_en_rondas)
            if self.centro is None:
                n = cuentas.sum()
                self.centro = (cuentas.unsqueeze(1) * medias).sum(0) / n
                entre = ((medias - self.centro) ** 2 * cuentas.unsqueeze(1)).sum(0) / n
                self.escala = (torch.diagonal(covarianza) + entre).sqrt()
            x, y, w = self.sinteticos(cuentas, medias, factores, self.muestras)
            inicio = self.pesos if self.pesos is not None else torch.zeros(len(cuentas), x.shape[1])
            iteraciones = self.iteraciones if self.pesos is not None else 100
            self.pesos = self.resolver(x, y, w, inicio, float(cuentas.sum()), iteraciones)

        if self.pesos is not None:
            if not self.puntos or not torch.equal(self.puntos[-1], self.pesos):
                self.puntos.append(self.pesos.clone())
            nuevo["lr_pesos"] = self.pesos.to(nuevo["lr_pesos"].dtype)
            nuevo["lr_centro"] = self.centro.to(nuevo["lr_centro"].dtype)
            nuevo["lr_escala"] = self.escala.to(nuevo["lr_escala"].dtype)
        return nuevo


    def paso_final(self, fiables):
        '''Un paso de DANE: problema sintetico + (gradiente real - gradiente sintetico) de cada cliente'''

        if self.pesos is None:
            return None
        cuentas, medias, factores, _ = self.gaussianas(fiables, con_formas=True)
        x, y, w = self.sinteticos(cuentas, medias, factores, self.muestras_final)
        n_total = float(cuentas.sum())
        n_clases = len(cuentas)

        # Solo los gradientes de clientes fiables con todas sus clases coherentes
        usar = {}
        for cid, lista in self.gradientes.items():
            if cid not in fiables or cid in self.permutaciones:  # el gradiente de uno reetiquetado no sirve
                continue
            validos = [(g, punto, n) for g, punto, n in lista if bool(self.validas[cid][n >= self.minimo].all())]
            for g, punto, cuentas_cliente in validos:
                usar.setdefault(punto, []).append((cid, g, cuentas_cliente))
        if not usar:
            return self.pesos

        # Correccion de cada cliente: su gradiente real menos el sintetico con sus mismas cuentas
        correcciones = {}
        for punto, lista in usar.items():
            G = self.gradiente_sintetico(x, y, self.puntos[punto], n_clases).double()
            for cid, g, cuentas_cliente in lista:
                correcciones.setdefault(cid, []).append(g - torch.einsum("c,cij->ij", cuentas_cliente, G))

        # Si un cliente ha mandado varios (en rondas distintas) se promedian. Red de seguridad: una
        # correccion desproporcionada (por ejemplo, un ataque que no se haya detectado) no entra
        por_cliente = {cid: sum(l) / len(l) for cid, l in correcciones.items()}
        relativa = {cid: float(c.norm()) / max(float(self.gradientes[cid][0][2].sum()), 1.0) for cid, c in por_cliente.items()}
        mediana = sorted(relativa.values())[len(relativa) // 2]
        correccion = torch.zeros(n_clases, x.shape[1], dtype=torch.float64)
        for cid, c in por_cliente.items():
            if relativa[cid] <= 10 * mediana:
                correccion += c

        pesos = self.resolver(x, y, w, self.pesos, n_total, self.iteraciones_final, correccion.float(), self.pesos.float())
        if not torch.isfinite(pesos).all():
            return self.pesos
        return pesos

