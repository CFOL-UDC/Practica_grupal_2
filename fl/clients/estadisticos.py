"""Cliente del reto: en vez de entrenar, sube estadísticos de sus datos para calcular un LDA."""

import torch
import torch.nn.functional as F
from torch import nn

from fl.clients.base import Client, ClientUpdate
from fl.reto_ridge import bytes_ridge, comprimir_ridge


class ClienteEstadisticos(Client):
    '''No entrena con SGD: calcula las cuentas, sumas y dispersión por clase de sus datos'''

    def __init__(self, cid, dataset, *, minimo=5, rango=16, **kwargs):
        super().__init__(cid, dataset, **kwargs)

        # Solo mandamos la suma de una clase si tiene al menos este nº de ejemplos
        # (asi nunca se sube algo calculado con un ejemplo suelto)
        self.minimo = minimo

        # Para RDA: el cliente se acuerda de lo que ya ha mandado (vive toda la simulacion)
        self.enviado = False
        self.ridge_enviado = False
        self.formas_enviadas = set()
        self.minimo_forma = 10  # la forma de una clase necesita mas ejemplos que su media
        self.umbral_ejemplo = 0.9  # ninguna fila ni direccion que se suba puede tener un coseno mayor con un solo ejemplo
        self.presupuesto = 160 * 1024  # bytes que se pueden subir por ronda (lo fija el reto)
        self.rango = rango  # RDA de bajo rango: cuantas direcciones propias manda de cada clase

    def gradiente_agregado(self, z, y, presentes, pesos, intentos=40):
        '''Gradiente de la entropia cruzada en W_t, sumado sobre los ejemplos de las clases de 'presentes'.

        Es una suma sobre muchos ejemplos, pero sus pesos (p - y) se concentran en los ejemplos que el
        modelo confunde: una fila puede quedar casi encima de un solo ejemplo. Si alguna fila tiene un
        coseno mayor que 'umbral_ejemplo' (el maximo que alcanzan las medias de clase) con un ejemplo, ese ejemplo
        se quita de la suma y se repite. Devuelve (gradiente, cuentas por clase de los ejemplos usados),
        o (None, None) si no queda nada que mandar.'''

        usar = presentes[y].clone()
        for _ in range(intentos):
            indices = torch.nonzero(usar).flatten()
            if len(indices) == 0:
                return None, None
            a, etiquetas = z[indices], y[indices]
            p = torch.softmax(a @ pesos.T, 1)
            p[torch.arange(len(etiquetas)), etiquetas] -= 1
            g = p.T @ a
            coseno = (F.normalize(g[:, :-1], dim=1) @ F.normalize(a[:, :-1], dim=1).T).abs()
            cercanas = coseno.amax(1) > self.umbral_ejemplo
            if not cercanas.any():
                return g, torch.bincount(etiquetas, minlength=len(presentes)).double()
            usar[indices[coseno[cercanas].argmax(1)]] = False
        return None, None

    def local_train(self, global_model: nn.Module) -> ClientUpdate:
        '''Devuelve los estadisticos del cliente en vez de pesos entrenados'''

        # El nº de clases lo sacamos del sesgo de la ultima capa
        n_clases = list(global_model.parameters())[-1].shape[0]

        # Cogemos todos los datos del cliente de una vez (son pocos)
        x = torch.stack([self.dataset[i][0] for i in range(len(self.dataset))]).double()
        y = torch.tensor([int(self.dataset[i][1]) for i in range(len(self.dataset))])

        # Cuantos ejemplos hay de cada clase y la suma de sus embeddings
        cuentas = torch.bincount(y, minlength=n_clases).double()
        sumas = torch.zeros(n_clases, x.shape[1], dtype=torch.float64)
        sumas.index_add_(0, y, x)

        # Dispersion dentro de cada clase: restamos a cada ejemplo la media de su clase
        medias = sumas / cuentas.clamp(min=1).unsqueeze(1)
        centrados = x - medias[y]
        dispersion = centrados.T @ centrados / len(x)

        # Solo las sumas de las clases con suficientes ejemplos
        presentes = cuentas >= self.minimo

        estadisticos = {
            "cuentas": cuentas.float(),
            "control": torch.ones(1),  # siempre vale 1, el servidor lo usa para ver si lo han tocado
        }
        ocupado = 4 * n_clases + 4

        # Con el modelo RDA, lo del LDA solo se manda una vez (los datos no cambian) y se deja
        # sitio para las formas. Con el modelo lineal se manda siempre, como en la version 1
        proyeccion = global_model.state_dict().get("proyeccion")
        blanqueo = global_model.state_dict().get("blanqueo")
        rda = proyeccion is not None or blanqueo is not None
        margen = 1024  # nunca apuramos el presupuesto del todo
        if not rda or not self.enviado:
            # v5: se mandan las medias (no las sumas): en float16 aguantan que las multipliquen por un factor grande
            estadisticos["medias"] = medias[presentes].float()
            d = x.shape[1]
            ocupado += 2 * int(presentes.sum()) * d
            # v5: la dispersion solo hace falta hasta que el servidor tiene suficientes (deja sitio al resto)
            pedir = global_model.state_dict().get("pedir_dispersion")
            tam = d * (d + 1) // 2 + 8 * d  # triangulo en int8 + escala y diagonal en float32 (ver el codec)
            if pedir is None or (float(pedir.flatten()[0]) > 0.5 and ocupado + tam <= self.presupuesto - margen):
                estadisticos["dispersion"] = dispersion.float()
                ocupado += tam
            self.enviado = True

        # v5: si el modelo trae una regresion logistica, mandamos el gradiente de la perdida en nuestros
        # datos en ese punto (una suma sobre todos nuestros ejemplos, como las sumas por clase), si cabe
        lr_pesos = global_model.state_dict().get("lr_pesos")
        tam = 0 if lr_pesos is None else lr_pesos.numel() + 12 * lr_pesos.shape[0]  # int8 + escala, sesgo y clases en float32
        if lr_pesos is not None and lr_pesos.abs().sum() > 0 and ocupado + tam <= self.presupuesto - margen:
            estado = global_model.state_dict()
            z = (x - estado["lr_centro"].double()) / estado["lr_escala"].double()
            z = torch.cat([z, torch.ones(len(z), 1, dtype=torch.float64)], 1)
            gradiente, usadas = self.gradiente_agregado(z, y, presentes, lr_pesos.double())
            if gradiente is not None:
                estadisticos["lr_grad"] = gradiente.float()
                estadisticos["lr_grad.cuentas"] = usadas.float()
                ocupado += tam

        # RDA: si el modelo global ya trae las direcciones, mandamos la forma de nuestras clases
        if proyeccion is not None and proyeccion.abs().sum() > 0:
            formas, clases = self.formas(x, y, cuentas, proyeccion.double(), ocupado)
            if len(clases) > 0:
                estadisticos["formas"] = formas.float()
                estadisticos["formas.clases"] = clases.float()

        # RDA de bajo rango: si el modelo trae el blanqueo, mandamos las direcciones propias de cada clase
        if blanqueo is not None and blanqueo.abs().sum() > 0:
            vectores, valores, clases = self.formas_bajo_rango(x, y, cuentas, blanqueo.double(), ocupado)
            if len(clases) > 0:
                estadisticos["vectores"] = vectores.float()
                estadisticos["valores"] = valores.float()
                estadisticos["formas.clases"] = clases.float()
                ocupado += vectores.numel() + 8 * valores.numel() + 4 * len(clases)

        # El ridge usa el espacio que sobra de la estrategia por pares.
        frecuencias = global_model.state_dict().get("ridge_frecuencias")
        if frecuencias is not None and not self.ridge_enviado:
            seleccion = cuentas >= max(5, self.minimo)
            dim = x.shape[1] + frecuencias.shape[1]
            tam = bytes_ridge(dim, int(seleccion.sum()))
            if seleccion.any() and ocupado + tam <= self.presupuesto - margen:
                fases = global_model.state_dict()["ridge_fases"]
                estadisticos.update(comprimir_ridge(x.float(), y, cuentas, seleccion, frecuencias, fases))
                self.ridge_enviado = True

        return ClientUpdate(self.cid, estadisticos, self.n_samples, {})

    def pendientes(self, cuentas, caben):
        '''Clases cuya forma aun no hemos mandado, primero las que tienen mas ejemplos'''
        orden = [c for c in torch.argsort(cuentas, descending=True).tolist()
                 if cuentas[c] >= self.minimo_forma and c not in self.formas_enviadas]
        return torch.tensor(orden[:caben], dtype=torch.long)

    def formas_bajo_rango(self, x, y, cuentas, blanqueo, ocupado):
        '''Para cada clase, las direcciones en las que su forma mas se aleja de la comun'''

        d = x.shape[1]
        r = self.rango
        por_clase = r * d + 8 * r + 4  # bytes ya comprimido (vectores en int8, ver el codec)
        clases = self.pendientes(cuentas, max(0, (self.presupuesto - ocupado - 1024) // por_clase))

        # Con el blanqueo la forma comun es una esfera (la identidad)
        z = x @ blanqueo
        vectores, valores, enviadas = [], [], []
        for c in clases.tolist():
            zc = z[y == c]
            centrados = zc - zc.mean(0)
            forma = centrados.T @ centrados / len(zc)

            # Nos quedamos con las r direcciones en las que mas difiere de la esfera
            dif, direcciones = torch.linalg.eigh(forma - torch.eye(d, dtype=torch.float64))
            mejores = torch.argsort(dif.abs(), descending=True)[:r]
            self.formas_enviadas.add(c)

            # Con pocos ejemplos, una direccion puede quedar casi encima de un ejemplo concreto (y su valor
            # da su distancia a la media): si pasa, la forma de esta clase no se manda
            coseno = (F.normalize(direcciones[:, mejores].T, dim=1) @ F.normalize(centrados, dim=1).T).abs()
            if coseno.max() > self.umbral_ejemplo:
                continue
            vectores.append(direcciones[:, mejores].T)
            valores.append(dif[mejores])
            enviadas.append(c)

        if vectores:
            return torch.stack(vectores), torch.stack(valores), torch.tensor(enviadas)
        return torch.zeros(0, r, d), torch.zeros(0, r), torch.zeros(0, dtype=torch.long)

    def formas(self, x, y, cuentas, proyeccion, ocupado):
        '''Dispersion de cada clase en las direcciones del servidor, las que quepan en el presupuesto'''

        k = proyeccion.shape[0]
        por_clase = k * (k + 1) // 2 + 4 * k + 4  # bytes de una forma ya comprimida (ver el codec)
        caben = max(0, (self.presupuesto - ocupado - 1024) // por_clase)

        # Primero las clases con mas ejemplos, que dan la forma mas fiable
        clases = self.pendientes(cuentas, caben)

        u = x @ proyeccion.T
        formas = []
        for c in clases.tolist():
            uc = u[y == c]
            centrados = uc - uc.mean(0)
            formas.append(centrados.T @ centrados / len(uc))
            self.formas_enviadas.add(c)

        if formas:
            return torch.stack(formas), clases
        return torch.zeros(0, k, k), clases
