# Preguntas AAGE (P2-2)

**1. ¿Por qué el modelo entrenado en batch se comporta como lo hace en el resto del flujo?**

* Relacionadlo con lo que muestran las curvas con ventana.

Para responder la pregutna, primero tememos que explcar funciona batch y como funciona continuo

* **Batch**: Se entrena una unica vez con el 20% de los datos (los primeros) y evalua con el 80% restante. Tiene un accuracy del 0.4478

* **Streaming**: Con el primer 20% de los datos unicamente entrenamos, pero con el 80% restante, va entrenando y evaluando con cada dato. Tiene un accuracy del 0.7135

Entonces, hemos graficado las curvas con ventanas deslizantes de 1000 ejemplos.

* **Tramo inicial (hasta los 2.5k aprox)**: los dos modelos obtienen resultados muy buenos al principio, practicamente identicos. 

* **Cambio en la distribucion**: sobre los 2.5k-3k la distribucion de los datos cambia y los dos modelos empiezan a empeorar:

    * **Batch**: Como no reentrena, solo evalua, y la distribucion de los datos ha cambiado, evalua con un modelo erroneo (se quedo obsoleta), por eso cae tanto y no mejora en ningun momento. Podemos ver que los resultados rondan todo el rato sobre el 0.4.

    * **Streaming**: Como el modelo sigue aprendiendo en cada iteracion, no deja que caiga tanto, quedandese en torno al 0.6-0.7 casi todo el tiempo.


* **Eventos puntuales**: Ocurren tambien eventos puntuales a lo largo del tiempo: en batch podemos ver momentos de mejoras puntuales (alrededor de 10k, 23k-24k o 30k-33k), seguidas de nuevas caidas. Esto no contradice lo dicho antes, ya que simplemente refleja que la distribucion vuelve a parecerse temporalmente la del 20% inicial con el que fue entrenado. 



---
**2. Detección de cambios**

* **2.1.** ¿Qué aporta el detector de cambios?

Aunque un modelo incremental aprende continuamente de los datos nuevos, tiene un problema importante: no olvida el pasado.

Y por que eso es un problema? porque si la distribucion de los datos cambia, no olvida como estaban antes distribuidos, no olvida lo aprendido antes.

Ese es el problema que buscamos solucionar: cuando olvidar lo que ya no sirve. 

Aqui es donde entra el detector de cambios: cuando encuentra un cambio en la distribucion de los datos, borra completamente el modelo y lo reentrena de cero. 


* **2.2.** ¿Qué pasa con un delta demasiado grande o demasiado pequeño?

El parametro **delta** controla la sensibilidad de ADWIN a la hora de decididr si se ha producido un cambio en los datos: cuanto mas alto es, mas sensible es, por lo tanto ante pequenhos cambios lo va a detectar y va a reentrenar. 

Si lo llevamos al extremo:

* Delta **gigantesco**: ante un pequenho cambio puntual, reentrenaria un modelo que funciona bien, y llevado al extemo, cada pocos datos reentrenaria, osea que estamos tirando a la basura modelos validos.

* Delta **enano**: no detecta apenas cambios, y si lo llavamos al extremo, nunca cambiaria, por lo que seria lo mismo que no tener el detector de cambios.


---
**3. ¿Por qué un modelo adaptativo como HAT o ARF tiende a superar a GaussianNB en presencia de cambios conceptuales?**

Se ve una diferencia muy clara entre modelos mas tradicionales/incrementales simples y los adaptativos:

* GaussianNB (sklearn) 0.4478 de accuracy. 
* GaussianNB (River) 0.71 de accuraccy. 
* HAT (pipeline) 0.806 de accuracy.
* GaussianNB (river + adwin) 0.811 de accuracy
* ARF 0.875

Los modelos adaptativos como HAT y ARF tienden a superar a los otros por varias cosas:

* Frente a GaussianNB de base: Al ser incremental no tiene forma de olidar datos antiguos cuando cambia la distribucion mientras que HAT y ARF llevan integrados mecanismos para detectar cambios y adaptarse.

* Frente a GaussianNB + ADWIN: Aunque consigue igualar a HAT, eso solo pasa con un delta muy alto, que reinicia muchas veces el modelo, tirando a la basura todo lo aprendido. Ademas sigue siendo bastante simple. HAT y ARF no necesitan borrar todo su modelo, solo sustituyen algunas ramas o arboles que han quedado obsoletos conservando lo que sigue siendo utiles. 

---
**4. ¿Por qué ARF suele ser más robusto que HAT?**
* Comentad el papel de los árboles adaptativos, las ventanas y la sustitución dinámica de modelos.
 

