# AAGE · Práctica 2: aprendizaje federado, aprendizaje continuo y reto

Grupo **Pulpo Gris**: Alicia Losada Sánchez, Carlos Orejuela Lluncor y Hugo Varela Sánchez.

La entrega tiene tres partes. La memoria (`memoria/memoria.pdf`) explica las decisiones y los
resultados de cada una.

| Parte | Qué es | Dónde está |
|---|---|---|
| 2.1 | Aprendizaje federado desde cero en PyTorch (Fashion-MNIST) | `run.py`, `plot.py`, `configs/`, `fl/`, `scripts/`, `tests/` |
| 2.2 | Aprendizaje continuo con River (Elec2) | `continuo/` |
| Reto | Aprendizaje federado con 100 clientes y atacantes | `reto.py`, `configs/reto.yaml`, `fl/`, `scripts/reto_ataques.py` |
| | Envío final del reto (el mejor envío válido) | `reto/envio.zip` |

## Instalación

Requiere Python 3.10 o superior; basta con la CPU. Los paquetes están en `requirements.txt`
(`torch`, `torchvision`, `numpy`, `pyyaml`, `matplotlib`, `pytest`, `river` y `scikit-learn`). En
Linux sin GPU conviene instalar antes la versión de torch para CPU, que ocupa mucho menos:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

```bash
# Opción A: conda (el entorno con conda, los paquetes con pip)
conda create -n aage python=3.11
conda activate aage
pip install -r requirements.txt

# Opción B: venv
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Solo para abrir los notebooks de la parte 2.2
pip install notebook
```

Datos:

- **Fashion-MNIST** (2.1) se descarga automáticamente en `data/` la primera vez (~30 MB).
- **Elec2** (2.2) lo descarga River la primera vez en `~/river_data/Elec2/electricity.csv`. Si la
  descarga falla, basta con dejar ese archivo en esa ruta.
- **Datos del reto**: vienen en el kit del reto y van en `data/reto/`. No están en el repositorio.

Todos los comandos se ejecutan desde la raíz del repositorio.

## Parte 2.1: aprendizaje federado

```bash
python run.py                                         # configuración por defecto
python run.py --config configs/examples/iid.yaml      # un ejemplo
python run.py --set partition.alpha=1.0 client.local_epochs=5 server.fraction=1.0
```

Toda ejecución parte de [configs/default.yaml](configs/default.yaml), donde están comentadas todas
las opciones. `--config` y `--set` solo indican lo que cambia.

| Qué | Cómo |
|---|---|
| Reparto IID, Dirichlet(α) o k clases por cliente | `partition.type=iid`, `dirichlet` o `shards` (`partition.alpha`, `partition.classes_per_client`) |
| Modelo | `model.name=mlp` o `cnn` |
| FedAvg | por defecto |
| FedProx | `client.fedprox_mu=0.01` (ejemplo: `configs/examples/fedprox.yaml`) |
| SCAFFOLD | `server.aggregator=scaffold` |
| Cuantización de la subida a 8 bits | `server.codec=int8` |
| Subida dispersa (top-k) | `server.codec=topk server.topk_fraction=0.1` |
| Centralizado (techo) | `python run.py --config configs/examples/centralized.yaml` |
| Solo local (suelo) | `python run.py --config configs/examples/local_only.yaml` |

Cada ejecución crea `runs/<nombre>/` con `config.json`, `metrics.csv` (una fila por ronda: accuracy
y pérdida en test, bytes transmitidos y tiempo) y `partition.png` (histograma de clases por
cliente). `python plot.py runs/a runs/b ...` dibuja la accuracy por ronda y frente a los MB
transmitidos.

**Reproducir los experimentos de la memoria.** `scripts/experiments.py` define las ejecuciones de
cada pregunta (q1 a q6, más `cnn` para comparar las variantes de la CNN):

```bash
python scripts/sweep.py all --jobs 3     # lanza todo; se puede cortar y relanzar sin perder lo hecho
python scripts/analyze.py all            # figuras en memoria/figuras/ y tablas en memoria/tablas/
```

`sweep.py` admite también una sola pregunta (`python scripts/sweep.py q1`), `--part 1/3` para
repartir el trabajo entre varios ordenadores y `--dry-run` para ver qué lanzaría.

## Parte 2.2: aprendizaje continuo con River

Tres notebooks en `continuo/`, que se ejecutan en orden de arriba abajo:

| Notebook | Contenido |
|---|---|
| `2_1_batchStreaming.ipynb` | Naive Bayes en batch (scikit-learn) frente al mismo modelo incremental en River, con evaluación progresiva |
| `2_2_driftAdwin.ipynb` | Detección de cambios con ADWIN y reinicio del modelo; barrido de δ y del tamaño del buffer |
| `2_3_adaptativo.ipynb` | Modelos adaptativos (Hoeffding Adaptive Tree y Adaptive Random Forest) con 3 semillas y comparación final |

```bash
jupyter notebook continuo/                                              # abrirlos
jupyter nbconvert --to notebook --execute --inplace continuo/*.ipynb    # o ejecutarlos todos
```

Las respuestas a las preguntas de la sección 2.4 del enunciado están en la memoria (sección 6) y en
`continuo/preguntas.md`.

## Reto

```bash
python reto.py --seeds 0 1 2                                     # simulación local, sin atacantes
python scripts/reto_ataques.py --ataque mezcla --seeds 0 1 2     # con un 20 % de atacantes
python scripts/reto_ataques.py --ataque mezcla --enteros --seeds 0 1 2   # los ataques tocan también la parte en int8
python reto.py --pack                                            # comprueba las reglas y crea envio.zip en la raíz
```

Ambos usan `configs/reto.yaml`, que es la configuración de la versión final. `reto_ataques.py`
simula los ataques del enunciado (`--ataque` admite `ninguno`, `permutar`, `desplazar`,
`aleatorias`, `invertir`, `escalar`, `ruido` y `mezcla`; `--fraccion` cambia la proporción de
atacantes; `--enteros` hace que los ataques toquen también los tensores en int8, como en la web). En
nuestras pruebas, cada semilla tarda entre 41 y 47 s.

**Estrategia.** Los clientes no entrenan con SGD. Suben estadísticos agregados de sus datos (número
de ejemplos, medias por clase con al menos 5 ejemplos, dispersión y formas de bajo rango de cada
clase, un gradiente de la regresión logística y una covarianza para el ridge), y el servidor
calcula el clasificador en forma cerrada: un RDA de bajo rango combinado con una regresión logística
(un paso de DANE) y un RDA por pares, calibrado según los ejemplos que sostienen cada clase. El ridge con
características aleatorias de Fourier se sigue calculando, pero desde la v12 no pesa en la predicción.
Antes de agregar, el servidor deshace los envíos invertidos o exagerados, descarta los que traen ruido y
corrige o descarta los clientes con etiquetas incoherentes; si lo único que no se puede deshacer es la
parte comprimida en int8, conserva los recuentos y las medias del cliente. Ningún vector que sube un
cliente supera un coseno de 0,90 con un ejemplo concreto, igual que una media de clase. La sección 7 de
la memoria cuenta cómo llegamos aquí, versión a versión, y todo lo que probamos.

**Resultado.** La versión final (v19) obtiene un **83,57 %** en la clasificación de la web, el primer
puesto, y un 83,57 % de media en local (10 semillas, 20 % de atacantes; 83,41 % si los ataques tocan también
la parte en int8, en 12 semillas). `reto/envio.zip` es ese envío, tal como se subió; el código de `fl/` y `configs/` es el
mismo, salvo algunos comentarios que ahora remiten a la memoria.

## Tests

```bash
pytest                    # todos
pytest tests/public       # los públicos del enunciado
pytest tests/extra        # los nuestros: repartos, modelos, agregadores, servidor, top-k y reto
```

## Estructura

```
run.py, plot.py         2.1: punto de entrada y gráficas
reto.py                 reto: simulación local y creación del envío
configs/                default.yaml, ejemplos de la 2.1 y reto.yaml
fl/
├── data.py             carga de datos y repartos (IID, Dirichlet, k clases por cliente)
├── models.py           MLP y CNN de la 2.1
├── server.py           ronda federada (Server) y referencia sin comunicación (LocalOnly)
├── clients/            FedAvg, FedProx, SCAFFOLD y, para el reto, el cliente de estadísticos
├── aggregators/        FedAvg, SCAFFOLD y los agregadores del reto (LDA, RDA, RDA + logística)
├── codecs/             sin compresión, int8, top-k y el codec de estadísticos del reto
├── reto_models.py      modelos del reto (LDA, RDA, RDA + logística + ridge)
├── reto_pares.py       RDA por pares del reto
├── reto_ridge.py       ridge con características de Fourier del reto
└── utils.py            configuración, semillas y registro
scripts/                experimentos de la 2.1 (experiments, sweep, analyze), ataques del reto y figura de sus versiones
tests/                  public/ (enunciado) y extra/ (nuestros)
continuo/               parte 2.2
reto/envio.zip          envío final del reto
memoria/                memoria en LaTeX y PDF
```
