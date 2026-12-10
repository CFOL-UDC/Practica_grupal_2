"""Pruebas de la estrategia del reto: ClienteEstadisticos + codec estadisticos + LDARobusto.

Usan datos sintéticos (nubes gaussianas), así que no necesitan data/reto.
"""

import torch
from torch import nn
from torch.utils.data import TensorDataset

from fl.aggregators.lda_robusto import LDARobusto
from fl.clients.estadisticos import ClienteEstadisticos
from fl.codecs.estadisticos import estadisticosCodeDecode

D, C = 16, 10


def nubes(n_por_clase=60, semilla=0):
    centros = 4 * torch.randn(C, D, generator=torch.Generator().manual_seed(0))
    g = torch.Generator().manual_seed(semilla)
    y = torch.arange(C).repeat_interleave(n_por_clase)
    x = centros[y] + torch.randn(len(y), D, generator=g)
    return x, y


def clientes(x, y, grupos, etiquetas=None):
    """Un cliente por grupo de clases (los ejemplos de cada clase se reparten entre los clientes
    que la tienen); ``etiquetas`` permite cambiar las de algún cliente."""
    dueno = torch.full((len(y),), -1)
    for c in range(C):
        tienen = [cid for cid, clases in enumerate(grupos) if c in clases]
        indices = torch.nonzero(y == c).flatten()
        for i, idx in enumerate(indices):
            dueno[idx] = tienen[i % len(tienen)]
    out = []
    for cid in range(len(grupos)):
        m = dueno == cid
        yc = y[m] if etiquetas is None or cid not in etiquetas else etiquetas[cid](y[m])
        out.append(ClienteEstadisticos(cid, TensorDataset(x[m], yc), minimo=5))
    return out


def ronda(cls, agregador, ataque=None):
    modelo = nn.Linear(D, C)
    codec = estadisticosCodeDecode()
    referencia = modelo.state_dict()
    updates = []
    for c in cls:
        u = c.local_train(modelo)
        payload = codec.encode(u.state_dict, referencia)
        if ataque and c.cid in ataque:
            payload = ataque[c.cid](payload)
        u.state_dict = codec.decode(payload, referencia)
        updates.append(u)
    agregador.global_state = {k: v.clone() for k, v in referencia.items()}
    return agregador.aggregate(updates)


def accuracy(estado, x, y):
    modelo = nn.Linear(D, C)
    modelo.load_state_dict(estado)
    return (modelo(x).argmax(1) == y).float().mean().item()


GRUPOS = [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8], [8, 9, 0], [1, 3, 5], [7, 9, 2], [0, 4, 8]]


def test_cliente_sube_estadisticos_correctos():
    x, y = nubes()
    m = y < 3
    estado = ClienteEstadisticos(0, TensorDataset(x[m], y[m]), minimo=5).local_train(nn.Linear(D, C)).state_dict
    assert estado["cuentas"].tolist() == [60, 60, 60] + [0] * 7
    # v5: se suben las medias de cada clase (aguantan mejor que las multipliquen por un factor grande)
    assert torch.allclose(estado["medias"], torch.stack([x[y == c].mean(0) for c in range(3)]), atol=1e-4)
    assert torch.allclose(estado["dispersion"], estado["dispersion"].T)


def test_no_sube_sumas_de_clases_con_pocos_ejemplos():
    x, y = nubes()
    m = (y == 0) | ((y == 1) & (torch.arange(len(y)) % 60 == 0))  # clase 1: un solo ejemplo
    estado = ClienteEstadisticos(0, TensorDataset(x[m], y[m]), minimo=5).local_train(nn.Linear(D, C)).state_dict
    assert estado["cuentas"][1] == 1
    assert estado["medias"].shape[0] == 1  # solo la clase 0


def test_payload_cabe_en_el_presupuesto_con_todas_las_clases():
    estado = {
        "cuentas": torch.full((100,), 10.0),
        "sumas": torch.randn(100, 384),
        "dispersion": torch.eye(384),
        "control": torch.ones(1),
    }
    payload = estadisticosCodeDecode().encode(estado, {})
    assert sum(t.numel() * t.element_size() for t in payload.values()) <= 160 * 1024


def test_codec_reconstruye_la_dispersion():
    a = torch.randn(D, 3 * D)
    dispersion = a @ a.T / (3 * D)
    estado = {"cuentas": torch.ones(C), "sumas": torch.zeros(0, D), "dispersion": dispersion, "control": torch.ones(1)}
    codec = estadisticosCodeDecode()
    dec = codec.decode(codec.encode(estado, {}), {})
    assert torch.allclose(dec["dispersion"], dispersion, atol=dispersion.abs().max().item() / 100)


def test_lda_no_depende_del_reparto():
    x, y = nubes()
    a = ronda(clientes(x, y, GRUPOS), LDARobusto())
    b = ronda(clientes(x, y, [list(range(C))]), LDARobusto())  # todos los datos en un cliente
    xt, yt = nubes(semilla=1)
    assert abs(accuracy(a, xt, yt) - accuracy(b, xt, yt)) < 0.02
    assert accuracy(a, xt, yt) > 0.95


def test_envio_exagerado_o_invertido_se_corrige():
    x, y = nubes()
    limpio = ronda(clientes(x, y, GRUPOS), LDARobusto())
    ataque = {0: lambda p: {k: v * 10 if v.is_floating_point() else v for k, v in p.items()},
              1: lambda p: {k: -v if v.is_floating_point() else v for k, v in p.items()}}
    agregador = LDARobusto()
    atacado = ronda(clientes(x, y, GRUPOS), agregador, ataque)
    assert not agregador.descartados
    assert torch.allclose(limpio["weight"], atacado["weight"], rtol=1e-3, atol=1e-3)


def test_envio_con_ruido_se_descarta():
    x, y = nubes()
    g = torch.Generator().manual_seed(0)
    ruido = {2: lambda p: {k: v + 0.1 * v.abs().max() * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                           for k, v in p.items()}}
    agregador = LDARobusto()
    ronda(clientes(x, y, GRUPOS), agregador, ruido)
    assert agregador.descartados == {2}


def test_envio_exagerado_tambien_en_int8_conserva_cuentas_y_medias():
    """v14: si el ataque exagera tambien la parte en int8 (y se recorta en +-127), la dispersion no se puede
    deshacer y se ignora, pero el cliente no se descarta: sus recuentos y medias viajan en float y se recuperan."""
    x, y = nubes()
    def exagerar(p):
        return {k: v * 10 if v.is_floating_point() else (v.float() * 10).round().clamp(-128, 127).to(v.dtype)
                for k, v in p.items()}
    agregador, limpio = LDARobusto(), LDARobusto()
    ronda(clientes(x, y, GRUPOS), agregador, {0: exagerar})
    ronda(clientes(x, y, GRUPOS), limpio)
    assert 0 not in agregador.descartados and 0 in agregador.estadisticos
    assert agregador.estadisticos[0]["dispersion"] is None
    assert torch.equal(agregador.estadisticos[0]["cuentas"], limpio.estadisticos[0]["cuentas"])
    assert torch.allclose(agregador.estadisticos[0]["sumas"], limpio.estadisticos[0]["sumas"], rtol=1e-2, atol=1e-1)


def test_etiquetas_desplazadas_se_reetiquetan():
    # v5: si las etiquetas de un cliente son una permutacion de las reales, se recuperan sus datos
    x, y = nubes()
    agregador = LDARobusto()
    estado = ronda(clientes(x, y, GRUPOS, {3: lambda yc: (yc + 1) % C}), agregador)
    assert agregador.permutaciones == {3: {7: 6, 8: 7, 9: 8}}  # el cliente 3 tiene las clases 6, 7 y 8
    assert not agregador.sospechosos
    xt, yt = nubes(semilla=1)
    assert accuracy(estado, xt, yt) > 0.95


def test_etiquetas_aleatorias_se_detectan():
    x, y = nubes()
    g = torch.Generator().manual_seed(1)
    agregador = LDARobusto()
    estado = ronda(clientes(x, y, GRUPOS, {3: lambda yc: torch.randint(0, C, yc.shape, generator=g)}), agregador)
    assert agregador.sospechosos | agregador.descartados == {3}  # (aqui la traza de su dispersion ya lo delata)
    assert not agregador.permutaciones
    xt, yt = nubes(semilla=1)
    assert accuracy(estado, xt, yt) > 0.95


# ---- Version 2: RDA ----

from fl.aggregators.rda_robusto import RDARobusto
from fl.reto_models import ModeloRDA


def test_modelo_rda_sin_correccion_es_el_lineal():
    modelo = ModeloRDA(D, C, 4)
    with torch.no_grad():
        modelo.weight.normal_()
        modelo.bias.normal_()
    x = torch.randn(7, D)
    assert torch.allclose(modelo(x), x @ modelo.weight.T + modelo.bias)


def test_cliente_rda_cabe_en_el_presupuesto():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3000, 384, generator=g)
    y = torch.arange(100).repeat_interleave(30)  # el peor caso: las 100 clases
    cliente = ClienteEstadisticos(0, TensorDataset(x, y), minimo=5)
    modelo = ModeloRDA(384, 100, 160)
    modelo.proyeccion.normal_()
    codec = estadisticosCodeDecode()
    for _ in range(3):  # primera vez (LDA + formas) y las siguientes (solo formas)
        payload = codec.encode(cliente.local_train(modelo).state_dict, modelo.state_dict())
        assert sum(t.numel() * t.element_size() for t in payload.values()) <= 160 * 1024


def ronda_rda(cls, agregador, modelo, ataque=None):
    codec = estadisticosCodeDecode()
    referencia = {k: v.clone() for k, v in modelo.state_dict().items()}
    updates = []
    for c in cls:
        u = c.local_train(modelo)
        payload = codec.encode(u.state_dict, referencia)
        if ataque and c.cid in ataque:
            payload = ataque[c.cid](payload)
        u.state_dict = codec.decode(payload, referencia)
        updates.append(u)
    agregador.global_state = referencia
    modelo.load_state_dict(agregador.aggregate(updates))


def test_rda_usa_las_formas_y_descarta_las_manipuladas():
    x, y = nubes()
    cls = clientes(x, y, GRUPOS)
    modelo = ModeloRDA(D, C, 4)
    agregador = RDARobusto(clientes_para_fijar=len(GRUPOS))
    ronda_rda(cls, agregador, modelo)  # 1ª ronda: LDA y se fijan las direcciones
    assert agregador.proyeccion is not None

    g = torch.Generator().manual_seed(0)
    ruido = {4: lambda p: {k: v + 0.1 * v.abs().max() * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                           for k, v in p.items()}}
    ronda_rda(cls, agregador, modelo, ruido)  # 2ª ronda: las formas
    assert agregador.descartados == {4}
    assert len(agregador.formas) == len(GRUPOS) - 1
    assert modelo.curvatura.abs().sum() > 0
    xt, yt = nubes(semilla=1)
    assert (modelo(xt).argmax(1) == yt).float().mean() > 0.95


# ---- Version 4: RDA de bajo rango ----

from fl.aggregators.rda_bajo_rango import RDABajoRango
from fl.reto_models import ModeloRDABajoRango


def test_modelo_rda2_sin_correccion_es_el_lineal():
    modelo = ModeloRDABajoRango(D, C, 4)
    with torch.no_grad():
        modelo.weight.normal_()
        modelo.bias.normal_()
    x = torch.randn(7, D)
    assert torch.allclose(modelo(x), x @ modelo.weight.T + modelo.bias)


def test_cliente_rda2_cabe_en_el_presupuesto():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3000, 384, generator=g)
    y = torch.arange(100).repeat_interleave(30)  # el peor caso: las 100 clases
    cliente = ClienteEstadisticos(0, TensorDataset(x, y), minimo=5, rango=16)
    modelo = ModeloRDABajoRango(384, 100, 128)
    modelo.blanqueo.copy_(torch.eye(384))
    codec = estadisticosCodeDecode()
    for _ in range(3):  # primera vez (LDA + formas) y las siguientes (solo formas)
        payload = codec.encode(cliente.local_train(modelo).state_dict, modelo.state_dict())
        assert sum(t.numel() * t.element_size() for t in payload.values()) <= 160 * 1024


def test_rda2_usa_las_formas_y_descarta_las_manipuladas():
    x, y = nubes()
    cls = clientes(x, y, GRUPOS)
    for c in cls:
        c.rango = 4
    modelo = ModeloRDABajoRango(D, C, 8)
    agregador = RDABajoRango(clientes_para_fijar=len(GRUPOS))
    ronda_rda(cls, agregador, modelo)  # 1ª ronda: LDA y se fija el blanqueo
    assert agregador.blanqueo is not None

    g = torch.Generator().manual_seed(0)
    ruido = {4: lambda p: {k: v + 0.1 * v.abs().max() * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                           for k, v in p.items()}}
    ronda_rda(cls, agregador, modelo, ruido)  # 2ª ronda: las formas
    assert agregador.descartados == {4}
    assert modelo.valores.abs().sum() > 0
    xt, yt = nubes(semilla=1)
    assert (modelo(xt).argmax(1) == yt).float().mean() > 0.95


# ---- Version 5: RDA + regresion logistica (DANE) ----

from fl.aggregators.rda_logistica import RDALogistica
from fl.reto_models import ModeloRDALogistica


def test_modelo_rda2lr_sin_logistica_es_el_rda2():
    modelo = ModeloRDALogistica(D, C, 4)
    with torch.no_grad():
        modelo.weight.normal_()
        modelo.bias.normal_()
        modelo.lr_pesos.normal_()
    x = torch.randn(7, D)
    assert torch.allclose(modelo(x), x @ modelo.weight.T + modelo.bias)  # lr_mezcla = [0, 1]: solo el RDA
    with torch.no_grad():
        modelo.lr_mezcla.copy_(torch.tensor([0.4, 1.5]))
    z = torch.cat([x, torch.ones(7, 1)], 1) @ modelo.lr_pesos.T
    rda = x @ modelo.weight.T + modelo.bias
    esperado = 0.6 * torch.log_softmax(rda / 1.5, 1) + 0.4 * torch.log_softmax(z, 1)
    assert torch.allclose(modelo(x), esperado, atol=1e-5)


def test_gradiente_del_cliente_es_el_de_la_perdida():
    x, y = nubes()
    m = y < 4
    cliente = ClienteEstadisticos(0, TensorDataset(x[m], y[m]), minimo=5)
    cliente.umbral_ejemplo = 1.01  # en 16 dimensiones el umbral de 384 no tiene sentido
    modelo = ModeloRDALogistica(D, C, 4)
    with torch.no_grad():
        modelo.lr_pesos.normal_(std=0.1)
        modelo.lr_centro.normal_()
        modelo.lr_escala.uniform_(1, 2)
    g = cliente.local_train(modelo).state_dict["lr_grad"]
    W = modelo.lr_pesos.clone().requires_grad_(True)
    z = torch.cat([(x[m] - modelo.lr_centro) / modelo.lr_escala, torch.ones(int(m.sum()), 1)], 1)
    torch.nn.functional.cross_entropy(z @ W.T, y[m], reduction="sum").backward()
    assert torch.allclose(g, W.grad, atol=1e-3)


def test_cliente_v5_cabe_en_el_presupuesto():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3000, 384, generator=g)
    y = torch.arange(100).repeat_interleave(30)  # el peor caso: las 100 clases
    cliente = ClienteEstadisticos(0, TensorDataset(x, y), minimo=5, rango=24)
    modelo = ModeloRDALogistica(384, 100, 128)
    modelo.blanqueo.copy_(torch.eye(384))
    modelo.lr_pesos.normal_()
    codec = estadisticosCodeDecode()
    for _ in range(3):  # primera vez (medias, dispersion, gradiente y formas) y las siguientes
        payload = codec.encode(cliente.local_train(modelo).state_dict, modelo.state_dict())
        assert sum(t.numel() * t.element_size() for t in payload.values()) <= 160 * 1024


def actualizacion_con_gradiente():
    x, y = nubes()
    m = y < 4
    cliente = ClienteEstadisticos(0, TensorDataset(x[m], y[m]), minimo=5)
    cliente.umbral_ejemplo = 1.01
    modelo = ModeloRDALogistica(D, C, 4)
    with torch.no_grad():
        modelo.lr_pesos.normal_(std=0.1)
    codec = estadisticosCodeDecode()
    u = cliente.local_train(modelo)
    exacto = u.state_dict["lr_grad"].clone()
    return u, codec, codec.encode(u.state_dict, modelo.state_dict()), exacto


def test_gradiente_invertido_o_exagerado_se_corrige():
    u, codec, payload, exacto = actualizacion_con_gradiente()
    agregador = RDALogistica()
    for ataque in [lambda v: v * 10, lambda v: -v]:
        u.state_dict = codec.decode({k: ataque(v) if v.is_floating_point() else v for k, v in payload.items()}, {})
        g, cuentas = agregador.comprobar_gradiente(u)
        assert torch.allclose(g.float(), exacto, atol=exacto.abs().max().item() / 100)
    # tambien si invierten los int8 (el producto int8 * escala no cambia de signo)
    u.state_dict = codec.decode({k: -v for k, v in payload.items()}, {})
    g, cuentas = agregador.comprobar_gradiente(u)
    assert torch.allclose(g.float(), exacto, atol=exacto.abs().max().item() / 100)


def test_gradiente_con_ruido_se_descarta():
    u, codec, payload, exacto = actualizacion_con_gradiente()
    g = torch.Generator().manual_seed(0)
    ruido = {k: v + 0.1 * v.abs().max() * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
             for k, v in payload.items()}
    u.state_dict = codec.decode(ruido, {})
    assert RDALogistica().comprobar_gradiente(u) is False


def test_rda2lr_de_extremo_a_extremo():
    x, y = nubes()
    cls = clientes(x, y, GRUPOS)
    for c in cls:
        c.rango = 4
        c.umbral_ejemplo = 1.01
    modelo = ModeloRDALogistica(D, C, 8)
    agregador = RDALogistica(clientes_para_fijar=len(GRUPOS), rondas=4, desde=1, cada=1, muestras=50,
                             muestras_final=100, dispersiones=4)
    for _ in range(4):  # LDA y blanqueo; logistica; formas y gradientes; paso final
        ronda_rda(cls, agregador, modelo)
    assert agregador.gradientes and float(modelo.lr_mezcla[0]) > 0
    xt, yt = nubes(semilla=1)
    assert (modelo(xt).argmax(1) == yt).float().mean() > 0.95


# --------------------------------------------------------------------------------------------------
# Nada de lo que se sube puede quedar casi encima de un ejemplo concreto


def cliente_384(semilla=0):
    """Un cliente con embeddings de 384 dimensiones y clases de 1, 2, 6 y 40 ejemplos."""
    g = torch.Generator().manual_seed(semilla)
    centros = torch.randn(4, 384, generator=g)
    y = torch.tensor([0] * 1 + [1] * 2 + [2] * 6 + [3] * 40)
    x = centros[y] + 0.8 * torch.randn(len(y), 384, generator=g)
    return ClienteEstadisticos(0, TensorDataset(x, y), minimo=5), x, y


def test_gradiente_no_usa_clases_con_menos_del_minimo():
    cliente, x, y = cliente_384()
    modelo = ModeloRDALogistica(384, 4, 4)
    with torch.no_grad():
        modelo.lr_pesos.normal_(std=0.05)
    estado = cliente.local_train(modelo).state_dict
    usadas = estado["lr_grad.cuentas"]
    assert usadas[0] == 0 and usadas[1] == 0  # las clases de 1 y 2 ejemplos no entran
    assert (usadas[2:] <= torch.tensor([6.0, 40.0])).all()


def test_ninguna_fila_del_gradiente_queda_encima_de_un_ejemplo():
    cliente, x, y = cliente_384()
    modelo = ModeloRDALogistica(384, 4, 4)
    with torch.no_grad():
        modelo.lr_pesos.normal_(std=0.05)
    estado = cliente.local_train(modelo).state_dict
    g = estado["lr_grad"][:, :-1]
    z = (x - modelo.lr_centro) / modelo.lr_escala
    coseno = (torch.nn.functional.normalize(g, dim=1) @ torch.nn.functional.normalize(z, dim=1).T).abs()
    assert coseno.max() <= cliente.umbral_ejemplo + 1e-6


def test_servidor_usa_las_cuentas_del_gradiente():
    u, codec, payload, exacto = actualizacion_con_gradiente()
    u.state_dict = codec.decode(payload, {})
    g, cuentas = RDALogistica().comprobar_gradiente(u)
    assert torch.equal(cuentas.float(), u.state_dict["lr_grad.cuentas"].float())
    # unas cuentas imposibles (mas ejemplos usados de los que hay) hacen que se ignore el gradiente;
    # v14: como los recuentos del cliente cuadran, el cliente no se descarta (False), solo su gradiente (None)
    falso = dict(payload)
    falso["lr_grad.cuentas"] = payload["lr_grad.cuentas"] + 1000
    u.state_dict = codec.decode(falso, {})
    assert RDALogistica().comprobar_gradiente(u) is None
    # si lo que no cuadra son los recuentos del cliente, si se descarta entero
    falso = dict(payload)
    falso["cuentas"] = payload["cuentas"] + 0.5
    u.state_dict = codec.decode(falso, {})
    assert RDALogistica().comprobar_gradiente(u) is False
