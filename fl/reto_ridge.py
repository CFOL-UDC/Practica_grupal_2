"""Ridge del reto a partir de sumas de productos y medias por clase."""
import torch
import torch.nn.functional as F


def mapa_fourier(dim, n):
    """Frecuencias y fases públicas, iguales en el cliente y el servidor."""
    generador = torch.Generator().manual_seed(307)
    frecuencias = 1.25 * torch.randn(dim, n, generator=generador)
    fases = 2 * torch.pi * torch.rand(n, generator=generador)
    return frecuencias, fases


def caracteristicas(x, frecuencias, fases):
    lineales = x / 5
    fourier = (F.normalize(x, dim=1) @ frecuencias + fases).cos()
    return torch.cat((lineales, fourier), dim=1)


def bytes_ridge(dim, clases):
    triangulo = dim * (dim - 1) // 2
    return (triangulo + 1) // 2 + 12 * dim + 2 * clases * dim


def comprimir_ridge(x, y, cuentas, seleccion, frecuencias, fases):
    """Agrega una sola dispersión por cliente y una media por clase con apoyo suficiente."""
    z = caracteristicas(x[seleccion[y]], frecuencias, fases)
    etiquetas = y[seleccion[y]]
    sumas = z.new_zeros((len(cuentas), z.shape[1])).index_add_(0, etiquetas, z)
    medias = sumas[seleccion] / cuentas[seleccion].float().unsqueeze(1)
    residuos = z - z.mean(0)
    cov = residuos.T @ residuos / len(z)

    # La diagonal va aparte. Para el resto guardamos dos valores por byte.
    dim = z.shape[1]
    filas, columnas = torch.triu_indices(dim, dim, offset=1)
    escalas = torch.triu(cov, diagonal=1).abs().amax(1).div(7).clamp_min(1e-10)
    niveles = (cov[filas, columnas] / escalas[filas]).round().clamp(-7, 7).to(torch.int16)
    firma = z.new_zeros(dim).index_add_(0, filas, niveles.float())
    unidos = F.pad(niveles, (0, len(niveles) % 2), value=0) + 7
    codigo = (unidos[::2] + 16 * unidos[1::2] - 128).to(torch.int8)
    return {
        "ridge_codigo": codigo,
        "ridge_escala": escalas,
        "ridge_diagonal": cov.diagonal().clone(),
        "ridge_firma": firma,
        "ridge_medias": medias.half(),
    }


def leer_ridge(envio, control, cuentas, minimo, dim):
    """Comprueba un envío y recupera su covarianza y sus medias por clase."""
    if set(envio) != {"ridge_codigo", "ridge_escala", "ridge_diagonal", "ridge_firma", "ridge_medias"}:
        return None
    if control.shape != (1,) or control.abs().item() < 1e-6 or not torch.isfinite(control).all():
        return None
    if cuentas.ndim != 1 or not torch.isfinite(cuentas).all():
        return None
    cuentas = cuentas.float() / control
    if (cuentas < 0).any() or (cuentas - cuentas.round()).abs().max() > .001:
        return None
    cuentas = cuentas.round()
    presentes = cuentas >= minimo
    codigo = envio["ridge_codigo"]
    triangulo = dim * (dim - 1) // 2
    if codigo.dtype != torch.int8 or codigo.shape != ((triangulo + 1) // 2,):
        return None

    escalas = envio["ridge_escala"].float() / control
    diagonal = envio["ridge_diagonal"].float() / control
    firma = envio["ridge_firma"].float() / control
    medias = envio["ridge_medias"].float() / control
    if any(v.shape != (dim,) for v in (escalas, diagonal, firma)):
        return None
    if not presentes.any() or medias.shape != (int(presentes.sum()), dim):
        return None
    if not all(torch.isfinite(v).all() for v in (escalas, diagonal, firma, medias)):
        return None
    if (escalas <= 0).any() or (diagonal < 0).any():
        return None
    # Las características de Fourier tienen módulo a lo sumo uno.
    if medias[:, 384:].abs().max() > 1.002 or diagonal[384:].max() > 1.002:
        return None

    filas, columnas = torch.triu_indices(dim, dim, offset=1)
    pares = codigo.int() + 128
    niveles = torch.stack((pares % 16, pares // 16), dim=1).flatten()[:triangulo] - 7
    if niveles.max() > 7:
        return None
    firma_real = firma.new_zeros(dim).index_add_(0, filas, niveles.float())
    # Una inversión de los enteros cambia los nibbles. Se descarta esa dispersión.
    if (firma_real - firma).abs().max() > .02:
        return None
    valores = niveles * escalas[filas]
    cota = (diagonal[filas] * diagonal[columnas]).sqrt()
    if (valores.abs() > cota + .51 * escalas[filas] + .0001).any():
        return None
    cov = torch.diag(diagonal)
    cov[filas, columnas] = valores
    cov[columnas, filas] = valores
    return cuentas[presentes], torch.where(presentes)[0], medias, cov


def resolver_ridge(resumenes, n_clases, dim, regularizacion=.025):
    """Resuelve el ridge con intercepto a partir de Phi.T @ Phi y Phi.T @ Y."""
    if not resumenes:
        return None

    masa = torch.zeros(n_clases, dtype=torch.float64)
    productos_clase = torch.zeros(n_clases, dim, dtype=torch.float64)
    gram = torch.zeros(dim, dim, dtype=torch.float64)
    for cuentas, clases, medias, cov in resumenes:
        n = cuentas.sum().double()
        sumas = cuentas.double().unsqueeze(1) * medias.double()
        media = sumas.sum(0) / n
        gram += n * (cov.double() + media[:, None] @ media[None, :])
        masa.index_add_(0, clases, cuentas.double())
        productos_clase.index_add_(0, clases, sumas)
    n = masa.sum()
    media = productos_clase.sum(0) / n
    cov = gram / n - media[:, None] @ media[None, :]
    escala = cov.diag().clamp_min(.0001).sqrt()
    cov = cov / (escala[:, None] * escala[None, :])
    diagonal_minima = torch.linalg.eigvalsh(cov)[0]
    cov.diagonal().add_(regularizacion + (-diagonal_minima).clamp_min(0))

    # Y es one-hot. Restamos la media para ajustar el intercepto sin regularizarlo.
    derecha = (productos_clase - masa[:, None] * media).T / n
    pesos = torch.linalg.solve(cov, derecha / escala[:, None]) / escala[:, None]
    sesgo = masa / n - media @ pesos
    return pesos.float(), sesgo.float(), (masa / n).float()
