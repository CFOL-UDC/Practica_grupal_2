import torch

from fl.reto_ridge import bytes_ridge, caracteristicas, comprimir_ridge, leer_ridge, mapa_fourier, resolver_ridge


def resumen_sin_cuantizar(z, y, clases):
    cuentas = torch.bincount(y, minlength=clases).double()
    medias = z.new_zeros(clases, z.shape[1]).index_add_(0, y, z) / cuentas[:, None]
    centrado = z - z.mean(0)
    return cuentas, torch.arange(clases), medias, centrado.T @ centrado / len(z)


def test_ridge_agregado_coincide_con_el_ajuste_directo():
    generador = torch.Generator().manual_seed(7)
    z = torch.randn(60, 9, generator=generador, dtype=torch.float64)
    y = torch.arange(len(z)) % 3
    partes = [(z[:24], y[:24]), (z[24:], y[24:])]
    resumenes = [resumen_sin_cuantizar(x, etiquetas, 3) for x, etiquetas in partes]
    pesos, sesgo, prior = resolver_ridge(resumenes, 3, 9)
    objetivo = torch.eye(3, dtype=z.dtype)[y]
    delta = z - z.mean(0)
    varianzas = delta.square().mean(0)
    directo = torch.linalg.solve(
        delta.T @ delta / len(z) + .025 * torch.diag(varianzas),
        delta.T @ objetivo / len(z),
    )
    assert torch.allclose(pesos.double(), directo, atol=1e-7)
    assert torch.allclose(sesgo.double(), objetivo.mean(0) - z.mean(0) @ directo, atol=1e-7)
    assert torch.allclose(prior.double(), objetivo.mean(0), atol=1e-7)


def test_compresion_solo_incluye_medias_de_clases_con_apoyo():
    x = torch.randn(17, 384, generator=torch.Generator().manual_seed(10))
    y = torch.tensor([0] * 8 + [1] * 7 + [2] * 2)
    cuentas = torch.bincount(y, minlength=100).float()
    frecuencias, fases = mapa_fourier(384, 96)
    seleccion = cuentas >= 5
    envio = comprimir_ridge(x, y, cuentas, seleccion, frecuencias, fases)
    tam = sum(t.numel() * t.element_size() for t in envio.values())
    assert tam == bytes_ridge(480, 2)
    n, clases, medias, cov = leer_ridge(envio, torch.ones(1), cuentas, 5, 480)
    z = caracteristicas(x, frecuencias, fases)
    assert n.tolist() == [8, 7]
    assert clases.tolist() == [0, 1]
    assert torch.allclose(medias, torch.stack((z[:8].mean(0), z[8:15].mean(0))), atol=.001)
    assert torch.allclose(cov.diag(), z[:15].var(0, unbiased=False), atol=1e-6)

    alterado = dict(envio, ridge_firma=envio["ridge_firma"] + 1)
    assert leer_ridge(alterado, torch.ones(1), cuentas, 5, 480) is None
