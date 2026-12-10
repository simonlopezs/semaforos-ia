# 09. Técnicas modernas para entrenar barato (sin hardware nuevo)

Investigación del 10-dic-2026. Contexto: el cuello de botella es el simulador (Rust `Core.step` 47 % + mini física 39 % del
episodio de ~30 s; la red y torch son ~3 %, ver 07). Presupuesto de hardware 0, Ryzen 7 5700G (16 hilos, AVX2), sin NVIDIA.
Las fuentes con URL se verificaron en la búsqueda; las marcadas «(id de memoria)» no se re-abrieron y conviene confirmarlas antes de citarlas.

## 1. Qué es cada técnica y qué dice para este proyecto

**RL basado en modelo (Dreamer, MuZero, MBPO).** Se aprende un modelo del entorno y se entrena la política «soñando» dentro de él;
el simulador real solo corrige. Dreamer V3 (2023, arXiv 2301.04104, id de memoria) y MBPO (2019, arXiv 1906.08253, id de memoria) ganan 10-100x en muestras en
control continuo. Aquí ya tenemos medio modelo: la predictora (mini física LTM + residuales). Pero esa predictora es un
modelo *de consecuencias a 2 pulsos*, no un simulador de episodios de 75 min: los errores se acumulan en horizontes largos y
ES/actor-critic explotaría esos errores (el problema clásico de «model exploitation»). Veredicto: **después** (E3), y solo
como «episodios cortos soñados + validación en el simulador real». MuZero/planificación con búsqueda: no (el costo de
planificar es mayor que el ahorro; la predictora ya hace un look-ahead de 1 paso).

**Simulador sustituto (surrogate) y offline RL.** Todo episodio real ya produce datos (obs, acción, consecuencia). Guardarlos y
reentrenar los residuales/el crítico con repetición (replay) es gratis en cómputo de simulación. Offline RL (CQL 2020, IQL 2021)
sirve para mejorar la política desde logs, pero con cuidado: los logs de ES son de políticas parecidas, poca diversidad.
Veredicto: **sí** para residuales y crítico (reuso de datos); offline RL de la política, después.

**Evolución multi-fidelidad (successive halving, Hyperband).** Evaluar a muchos candidatos con episodios cortos o sim gruesa y
dar el episodio completo solo a los mejores. Hyperband (2016, arXiv 1603.06560, id de memoria). Ya está en 07 (idea 5, ahorro estimado -30 %) con
riesgo: el atasco aparece tarde. Variante más segura: *ranking en dos etapas* con semilla compartida y descartar solo al
claramente peor (cola del 25 %) a los 40 min; y episodios cortos solo en generaciones iniciales (07 idea 6). Veredicto: **sí, con
cautela**; medir antes la correlación de rangos entre fitness a 30 min y a 75 min con datos ya guardados (costo cero).

**ES en subespacio / bajo rango / guiada.** Perturbar en un subespacio aleatorio o de bajo rango reduce la varianza del
gradiente para un mismo número de episodios. Guided ES (2018, arXiv 1806.10230, id de memoria) usa gradientes sustitutos como subespacio; ASEBO
(2019, id de memoria) adapta el subespacio. En LLMs: ESSA (2025, https://arxiv.org/html/2507.04453v1) y EGGROLL «Evolution Strategies at the Hyperscale»
(2025, https://arxiv.org/pdf/2511.16652) usan perturbaciones de rango r; LOREN (2025, https://arxiv.org/abs/2511.07971v1). No encontré un
artículo llamado «EvoLoRA». Todos ahorran *cómputo de la red* y memoria, que aquí es 3 %; no ahorran simulaciones. La parte
útil: con 114k parámetros y población 54, la dimensión es alta frente a la población, así que un subespacio guiado por el
gradiente de imitación/crítico (el «gradiente sustituto» de Guided ES) podría dar más señal por episodio. Veredicto:
**Guided ES: sí (barato de probar)**; LoRA/bajo rango: no (red demasiado pequeña).

**PBT (Population Based Training, 2017, arXiv 1711.09846, id de memoria).** Ajusta hiperparámetros (sigma, lr) durante el entrenamiento
copiando a los mejores. Cuesta una población de poblaciones: inviable con ~30 s por episodio. Alternativa gratis: adaptación
de sigma por regla 1/5 o por CMA, ya contemplada. Veredicto: no.

**Congelar, destilar, cuantizar, podar.** Entrenar solo cabezas (congelar percepción) reduce dimensión de ES: útil por
varianza, no por cómputo, y es natural en E3/E4 (transferir a otra ciudad ajustando solo la cabeza). Destilación, int8
(ONNX Runtime, OpenVINO), poda: la red cuesta 0,45 s de 30 s; **irrelevante** para entrenar. Solo podría importar en
despliegue en controlador real. Veredicto: congelar para E4 sí; el resto no.

**Ingeniería de CPU.** (a) Varias instancias por proceso Rust con estructura de arreglos (SoA) y recorrido por lotes, al estilo
EnvPool (2022, arXiv 2206.10558, id de memoria) y Brax/MJX: elimina el overhead de Python y de `clone()`, mejora caché; el simulador es ya Rust, así que el
techo es ~1,2-1,5x salvo que se vectorice entre copias con SIMD (AVX2: 8 float32). La mini física ya está «limitada por
cómputo» (07 §4), buen candidato a SIMD sobre los 15 dirs por movimiento. (b) Procesos vs hilos: ya hay 14 procesos sobre
cupo de 4 núcleos; fijar procesos = núcleos es gratis. Subir el `CPUQuota` de 400 % a ~1 400 % cuando el equipo no se use para otra
cosa es el mayor ahorro único (3,5x) y no es técnica sino política de uso. (c) Mixed precision, torch.compile: sin efecto (red 3 %).
(d) iGPU Vega 8 (5700G): ROCm no soporta oficialmente Vega APU; Vulkan compute es posible pero son 8 CUs con memoria compartida
con la CPU (~0,5 TFLOPs): un simulador de tráfico por agentes con ramas no gana. **No realista.**

**Simuladores de tráfico rápidos y de fidelidad múltiple.** CityFlow (2019) es microscópico en C++ y rápido; LibSignal (2022,
https://arxiv.org/pdf/2211.10649) es una biblioteca de comparación sobre SUMO/CityFlow, no un simulador. LightSim (2026,
https://arxiv.org/abs/2602.21852) es un modelo de transmisión de celdas (macroscópico) en Python con >20 000 pasos/s en un núcleo; sus autores
reportan que conserva el orden de controladores frente a SUMO (dato de los autores, no independiente). Esto es justo un nivel
de fidelidad barato: **nuestra mini física LTM ya cumple ese papel**. Idea concreta: usar un modo meso/grueso del propio
simulador Rust (paso de 2 s en vez de 1 s, o sin cambios de carril) para las generaciones iniciales y verificar correlación de rangos.

**Cómo lo hacen los artículos de semáforos.** PressLight (2019, arXiv 1904.08117), CoLight (2019, arXiv 1905.05717), FRAP (2019, arXiv 1905.04722), MPLight
(2020, «Toward A Thousand Lights»), AttendLight (2021, arXiv 2101.05106) (ids de memoria): todos comparten parámetros entre intersecciones (una política,
muchas copias: cada episodio da N experiencias), usan observaciones locales con presión como recompensa (señal densa, muy
sample-efficient), entrenan en rejillas pequeñas y transfieren, y simulan episodios de ~1 h en CityFlow. Nosotros ya
compartimos pesos por verde; lo que **no** tenemos es recompensa local densa (E3, mérito local) ni entrenamiento en
subredes: ES usa un solo escalar por episodio de toda la ciudad, la señal más escasa posible. Entrenar en **subredes/corredores
recortados** (menos vehículos, episodio más barato, mismos pesos compartidos) y validar en la ciudad completa es probablemente el ahorro
algorítmico mayor.

## 2. Cómputo gratis o barato (solo nota, no usar ahora)

| Opción | Costo aprox. | Nota |
|---|---|---|
| Kaggle (CPU 4 núcleos, 30 h GPU/sem) | 0 | sesiones de 9-12 h; sin persistencia; sirve para barridos pequeños |
| Colab gratuito | 0 | 2 núcleos, interrumpible: poco útil para un simulador CPU |
| AWS/GCP spot, instancia 64 vCPU (c7a.16xlarge) | ~0,6-1,2 USD/h | cuenta AWS Poliedro existe; 14 procesos x 4 = ~4x más generaciones/h; ojo con la regla de gasto |
| Créditos de investigación (ANID/Chile, AWS Cloud Credits for Research, Google Cloud research credits) | 0 a miles de USD | requieren postulación; vale si esto se vuelve tesis o paper |

## 3. Tabla resumen

| Técnica | Ahorro esperado | Aplica aquí | Esfuerzo | Riesgo |
|---|---|---|---|---|
| Subir CPUQuota/procesos = núcleos libres | 3x (de 4 a ~14 núcleos) | sí | trivial | bajo (la máquina queda ocupada) |
| Skip opción central + `processes` al cupo (07) | ~7 % | sí | bajo | nulo |
| Entrenar en subredes/corredores recortados, pesos compartidos | 2-5x por episodio | sí | medio | medio (generalización a la ciudad completa) |
| Episodios cortos/fidelidad gruesa en generaciones iniciales + validar correlación de rangos | 30-50 % de esas generaciones | sí | bajo-medio | medio |
| Guided ES (subespacio de gradiente imitación/crítico) | menos episodios por mejora (no medido; 2-4x en el artículo) | sí | medio | medio |
| Predictor intermitente (cada k pulsos; ya existe `every_pulses`) | 40-65 % | sí, medir | bajo | medio-alto |
| Reuso de datos: replay para residuales y crítico | 0 simulaciones extra | sí | bajo | bajo |
| SIMD (AVX2) en la mini física Rust | 1,5-3x del 39 % = ~15-25 % del episodio | sí | medio | nulo (bit-idéntico verificable) |
| Batch de instancias SoA en un proceso Rust | 10-20 % | después | alto | bajo |
| Model-based (Dreamer/MBPO), sueños largos | 10x en teoría | después (E3) | alto | alto (explotación del modelo) |
| Offline RL de la política | variable | después | alto | alto |
| Successive halving/Hyperband por tramos | ~30 % | con cautela | alto | medio (07 idea 5) |
| PBT | negativo | no | alto | alto |
| LoRA/bajo rango, cuantización, poda, destilación, torch.compile, ONNX | ~0 (red = 3 %) | no | — | — |
| iGPU Vulkan/ROCm | ~0 o negativo | no | muy alto | alto |
| Spot/créditos | 4x o más | después, nota | bajo | gasto |

## 4. Top 5 de próximos pasos

1. **Cupo de CPU y procesos** (ahorro ~3x en pared; 07 ideas 2 y 3 suman ~7 %): `processes` = núcleos asignados y
   subir `CPUQuota` cuando se pueda; es lo único con ahorro grande sin riesgo.
2. **Medir correlación de rangos fitness corto vs completo** con los episodios ya guardados (costo ~0). Si Spearman ≥ 0,8 a 30 min,
   activar episodios cortos / descarte de la cola en las primeras generaciones (-30 a -50 % allí).
3. **Entrenar en subredes** recortadas con pesos compartidos y reevaluar en la ciudad completa (-2 a -5x por episodio); es
   lo que hace la literatura (rejillas pequeñas, MPLight/AttendLight) y encaja con la arquitectura de pesos compartidos.
4. **SIMD AVX2 en `phys_run`** (Rust, bit-idéntico verificable con el test actual): ~-15 a -25 % del episodio.
5. **Guided ES con el gradiente de imitación/crítico como subespacio** + replay de datos para residuales: menos generaciones
   hasta el mismo TTI; probar en una corrida corta de 20 generaciones contra e2-d.

Fuera de la lista a propósito: model-based con sueños largos, offline RL, PBT, iGPU, cuantización (todos con mal costo/beneficio hoy).

## Fuentes con URL verificada

- ESSA: https://arxiv.org/html/2507.04453v1
- EGGROLL / Evolution Strategies at the Hyperscale: https://arxiv.org/pdf/2511.16652
- LOREN: https://arxiv.org/abs/2511.07971v1
- LightSim: https://arxiv.org/abs/2602.21852
- LibSignal: https://arxiv.org/pdf/2211.10649
