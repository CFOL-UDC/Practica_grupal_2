# Preguntas AAGE (P2-2)

**1. ¿Por qué el modelo entrenado en batch se comporta como lo hace en el resto del flujo?**

* Relacionadlo con lo que muestran las curvas con ventana.

Para responder la pregunta, primero tenemos que explicar cómo funciona cada enfoque:

* **Batch**: se entrena una única vez con el 20 % de los datos (los primeros) y se evalúa con el 80 % restante. Tiene una accuracy de 0,4478.

* **Streaming**: con el primer 20 % de los datos únicamente entrena, pero con el 80 % restante va prediciendo y entrenando con cada dato. Tiene una accuracy de 0,7135.

Como referencia, predecir siempre la clase mayoritaria del tramo evaluado da un 0,5756: el modelo batch queda incluso por debajo.

Hemos graficado las curvas con ventanas deslizantes de 1000 ejemplos:

* **Tramo inicial (hasta los 2.500 aprox.)**: los dos modelos obtienen resultados muy buenos (en torno al 0,84), prácticamente idénticos.

* **Cambio en la distribución**: sobre los 2.500-3.000 ejemplos la distribución de los datos cambia y los dos modelos empiezan a empeorar:

    * **Batch**: como no reentrena, solo evalúa, y la distribución de los datos ha cambiado, predice con un modelo que se ha quedado obsoleto. Por eso cae tanto y no se recupera: casi todo el tiempo se mueve entre el 0,3 y el 0,5, por debajo de la clase mayoritaria.

    * **Streaming**: como el modelo sigue aprendiendo en cada iteración, no cae tanto y se recupera, quedándose casi todo el tiempo entre el 0,6 y el 0,85.

* **Eventos puntuales**: en el modelo batch se ven también mejoras puntuales (hacia los 11.000, 24.000 y 31.000-33.000 ejemplos), seguidas de nuevas caídas. Esto no contradice lo anterior: simplemente refleja que, en esos tramos, la distribución vuelve a parecerse temporalmente a la del 20 % inicial con el que se entrenó.

---
**2. Detección de cambios**

* **2.1.** ¿Qué aporta el detector de cambios?

Aunque un modelo incremental aprende continuamente de los datos nuevos, tiene un problema importante: no olvida el pasado.

¿Y por qué es un problema? Porque si la distribución de los datos cambia, el modelo sigue recordando cómo estaban distribuidos antes, y lo aprendido entonces ya no sirve.

El detector de cambios resuelve justo eso: decide cuándo olvidar lo que ya no sirve. ADWIN vigila el error del modelo (1 si falla, 0 si acierta) y, cuando detecta que ha cambiado, reiniciamos el modelo. Como ADWIN detecta el cambio con algo de retraso, el modelo nuevo se entrena además con los últimos 5 ejemplos, que ya son de la distribución nueva.

En nuestros resultados, el GaussianNB incremental pasa de 0,7135 sin detector a 0,8187 con ADWIN (delta = 0,1 y buffer de 5 ejemplos). En la curva con ventana se ve dónde ayuda: en los tramos donde el modelo sin detector se hunde (hasta el 0,51 hacia los 12.000 y 24.000 ejemplos), el modelo con ADWIN se reinicia y se mantiene casi siempre por encima del 0,7.

* **2.2.** ¿Qué pasa con un delta demasiado grande o demasiado pequeño?

El parámetro **delta** controla la sensibilidad de ADWIN a la hora de decidir si se ha producido un cambio: cuanto más alto es, más sensible es, así que detecta cambios más pequeños y reinicia el modelo más a menudo. En nuestro flujo, con delta = 0,1 se detectan 99 cambios; con 0,01, 67; con 0,001, 40, y con 0,0001, solo 29.

Si lo llevamos al extremo:

* Delta **demasiado grande**: ante cualquier pequeña variación puntual (ruido) reiniciaría un modelo que funciona bien. Llevado al extremo, reiniciaría cada pocos datos, así que estaríamos tirando a la basura modelos válidos y el modelo nunca llegaría a aprender lo suficiente.

* Delta **demasiado pequeño**: apenas detecta cambios, o los detecta muy tarde. Llevado al extremo, nunca reiniciaría, y sería lo mismo que no tener detector.

En Elec2 los cambios son muy frecuentes, por eso el mejor resultado lo da el delta más alto que hemos probado (0,1): compensa reaccionar pronto aunque alguna detección sea una falsa alarma. Aun así, la diferencia entre deltas es pequeña (de 0,7870 a 0,8105 reiniciando sin buffer) comparada con no tener detector (0,7135).

---
**3. ¿Por qué un modelo adaptativo como HAT o ARF tiende a superar a GaussianNB en presencia de cambios conceptuales?**

Se ve una diferencia muy clara entre los modelos tradicionales o incrementales simples y los adaptativos:

* GaussianNB (sklearn): 0,4478 de accuracy.
* GaussianNB (River): 0,7135 de accuracy.
* HAT (pipeline): 0,8059 ± 0,0104 de accuracy (3 semillas).
* GaussianNB (River + ADWIN): 0,8187 de accuracy.
* ARF: 0,8751 ± 0,0005 de accuracy (3 semillas).

Los modelos adaptativos como HAT y ARF tienden a superar a los otros por varios motivos:

* **Frente a GaussianNB de base**: al ser incremental, no tiene forma de olvidar los datos antiguos cuando cambia la distribución, mientras que HAT y ARF llevan integrados mecanismos para detectar cambios y adaptarse.

* **Frente a GaussianNB + ADWIN**: llega a igualar e incluso superar ligeramente a HAT, pero solo con un delta muy alto, que reinicia el modelo unas 100 veces y tira a la basura todo lo aprendido en cada reinicio. HAT y ARF no necesitan borrar todo el modelo: solo sustituyen las ramas o los árboles que se han quedado obsoletos y conservan lo que sigue siendo útil.

* **Capacidad del modelo**: GaussianNB supone que cada variable sigue una gaussiana dentro de cada clase y que las variables son independientes entre sí, así que sus fronteras son muy sencillas. Un árbol puede representar interacciones entre variables (por ejemplo, que el efecto del precio dependa de la hora del día) y fronteras mucho más flexibles.

---
**4. ¿Por qué ARF suele ser más robusto que HAT?**

* Comentad el papel de los árboles adaptativos, las ventanas y la sustitución dinámica de modelos.

En nuestros resultados, ARF no solo acierta más (0,8751 frente a 0,8059), sino que es mucho más estable: su desviación típica entre semillas es 20 veces menor (0,0005 frente a 0,0104), y en la curva con ventana se mantiene casi siempre entre el 0,85 y el 0,92, mientras que HAT oscila más (entre el 0,72 y el 0,9) y su banda entre semillas es más ancha.

* **Árboles adaptativos**: HAT es un único árbol de Hoeffding adaptativo. Cada nodo vigila su propio error con un detector y, si detecta un cambio, empieza a entrenar un subárbol alternativo que acaba sustituyendo al antiguo cuando lo hace mejor. ARF usa árboles parecidos, pero entrena muchos a la vez (10 por defecto), cada uno con una versión distinta de los datos (online bagging) y con un subconjunto aleatorio de variables en cada división. Así, los árboles cometen errores distintos y, al votar entre todos, los errores de uno se compensan con los aciertos de los demás.

* **Ventanas**: los detectores (ADWIN en ambos casos) mantienen una ventana adaptativa de los errores recientes. En HAT, todo depende de lo que decidan los detectores de un solo árbol: una detección tardía o una falsa alarma afecta directamente a todas las predicciones. En ARF, cada árbol tiene sus propios detectores, así que un error de detección solo afecta a uno de los votos.

* **Sustitución dinámica de modelos**: cuando un detector de ARF da un aviso, empieza a entrenar un árbol de fondo en paralelo, y cuando confirma el cambio sustituye el árbol antiguo por ese árbol de fondo, que ya ha aprendido algo de la nueva distribución. Además, solo se sustituye el árbol afectado y el resto del bosque sigue funcionando. HAT, en cambio, sustituye subárboles dentro del único modelo que tiene, así que durante la transición todas las predicciones dependen de un árbol que todavía se está adaptando.

Por todo esto, ARF combina la adaptación a los cambios con la reducción de varianza de un conjunto de modelos, y eso lo hace más robusto que un único árbol adaptativo.
