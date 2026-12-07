"""Comparaciones entre clases con las medias y covarianzas del RDA."""
import torch


def ajustar_pares(medias, blanqueo, comun, clases_forma, formas, mezcla):
    """Calcula un discriminante lineal por par en la covarianza de esas dos clases."""
    n_clases, dim = medias.shape
    valores, vectores = torch.linalg.eigh(comun)
    corregir = vectores * valores.clamp_min(1e-8).rsqrt()
    mapa = (blanqueo @ corregir).float()
    centros = medias.float() @ mapa

    # Recuperar la estimación por clase y conservar sus direcciones principales.
    estimadas = (formas - (1 - mezcla) * comun) / mezcla
    estimadas = corregir.T @ estimadas @ corregir
    valores, vectores = torch.linalg.eigh(estimadas.float())
    rango = 40
    direcciones = torch.zeros(n_clases, dim, rango)
    desviaciones = torch.zeros(n_clases, rango)
    direcciones[clases_forma] = vectores[:, :, -rango:]
    desviaciones[clases_forma] = (valores[:, -rango:].clamp_min(0) - 1) * .28

    pesos = torch.zeros(n_clases, n_clases, dim + 1)
    pares = torch.triu_indices(n_clases, n_clases, 1)
    for i, j in zip(pares[0].split(128), pares[1].split(128)):
        ejes_i, ejes_j = direcciones[i], direcciones[j]
        escalas_i, escalas_j = desviaciones[i], desviaciones[j]
        diferencia = centros[i] - centros[j]

        # Resolver C_ij w = media_i - media_j con C_ij como identidad más dos formas de bajo rango.
        w = torch.zeros_like(diferencia)
        residuo = diferencia.clone()
        direccion = residuo.clone()
        norma = residuo.square().sum(1, keepdim=True)
        for _ in range(14):
            z = direccion.unsqueeze(2)
            pi = ejes_i.mT @ z
            pj = ejes_j.mT @ z
            producto = direccion + (ejes_i @ (escalas_i.unsqueeze(2) * pi)
                                     + ejes_j @ (escalas_j.unsqueeze(2) * pj)).squeeze(2)
            paso = norma / (direccion * producto).sum(1, keepdim=True).clamp_min(1e-14)
            w += paso * direccion
            residuo -= paso * producto
            nueva_norma = residuo.square().sum(1, keepdim=True)
            direccion = residuo + (nueva_norma / norma.clamp_min(1e-14)) * direccion
            norma = nueva_norma
        sesgo = -.5 * ((centros[i] + centros[j]) * w).sum(1)
        coef = torch.cat((w @ mapa.T, sesgo[:, None]), dim=1)
        pesos[i, j] = coef
        pesos[j, i] = -coef
    return pesos


def aplicar_pares(x, base, pesos, temperatura_rivales=None):
    """Reordena las clases candidatas con sus comparaciones por pares."""
    puntuaciones, clases = base.topk(5 if temperatura_rivales is None else 6)
    delta = puntuaciones.unsqueeze(2) - puntuaciones.unsqueeze(1)
    entrada = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    diferencias = []
    for z, indices in zip(entrada.split(128), clases.split(128)):
        modelos = pesos[indices.unsqueeze(2), indices.unsqueeze(1)]
        diferencias.append(torch.einsum("nkld,nd->nkl", modelos, z))
    local = torch.cat(diferencias)
    if temperatura_rivales is None:
        votos = (delta + .55 * local).sigmoid().sum(2)
    else:
        probabilidad = (puntuaciones / temperatura_rivales).softmax(1)
        votos = ((delta + .8 * local).sigmoid() * probabilidad[:, None, :]).sum(2)
    orden = votos.argsort(1, descending=True)
    return base.scatter(1, clases.gather(1, orden), puntuaciones)
