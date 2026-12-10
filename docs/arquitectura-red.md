# Arquitectura base de la red (acordada 10-12-2026)

Base para afinar, no definitiva: cada pieza y número es parámetro de la lista viva
(`docs/supuestos-modelo.md`, «Parámetros de arquitectura»). Contexto: entorno de la
sección «Contrato del entorno», estado del arte en `docs/investigacion/00-estado-del-arte.md`.

Enfoque «caja gris»: física que entendemos (filas en metros, matriz de virajes) más
aprendizaje donde la física no alcanza. Las ideas de Simón (geometría de las filas,
matriz de virajes por pista con intención, escenarios paralelos) son el centro.

## Piezas

1. **Percepción: grafo con memoria.** Nodos = cruces, aristas dirigidas = calles.
   - Codificador por movimiento (pista → calle de salida), pesos compartidos, con
     magnitudes físicas: metros de fila detenida y en marcha, ocupación ÷ capacidad,
     intención de viraje, distancia de la cola al cruce anterior, verdes vigentes.
     Agrega movimientos por cruce: entiende cruces de cualquier forma.
   - Mensajes entre cruces por las calles, **pesados por la matriz de virajes**;
     3–4 rondas (alcance de una onda de cola en 2–3 pulsos).
   - Memoria por cruce entre pulsos (red recurrente pequeña).
   - Nada atado a La Serena (A18).
2. **Predictora: mini simulador físico + corrección aprendida.**
   - Base: filas + matriz de virajes + verdes → próximo pulso (y 2–3).
   - Una red pequeña aprende el residuo (cambios de pista, motos, detenciones).
   - Conjunto de 3–5 copias: su discrepancia mide la incertidumbre.
   - Entrenamiento supervisado con datos del simulador Rust; validada contra
     escenarios paralelos exactos (clonar y re-simular).
3. **Decisora: una cabeza por verde** (pesos compartidos), 11 opciones −5..+5 s.
   Recibe, además del estado, **las consecuencias predichas de cada opción** para su
   verde (mirada de un paso de la predictora): decide viendo efectos imaginados.
4. **Evaluadora (crítico):** valor de la red completa (demora por venir), solo para
   entrenar, junto con el reparto del mérito por escenario paralelo (recompensa de
   diferencia por semáforo).

## Entrenamiento por etapas

| Etapa | Qué | Criterio para seguir |
|---|---|---|
| E0 | Varas: plan fijo, plan fijo optimizado (CMA-ES), max-pressure, Webster por pulso | tabla con semillas comunes |
| E1 | Predictora supervisada; validación contra escenarios paralelos reales | acierto de signo y magnitud por sobre el piso de caos |
| E2 | Decisora con estrategias evolutivas (OpenAI-ES) en el simulador real | supera al plan fijo optimizado en TTI B |
| E3 | Refinar con actor-crítico + recompensas de diferencia; comparar con E2 | se queda el que rinda |
| E4 | Generalidad: recortes de La Serena y Coquimbo; prueba en recorte nunca visto | rinde en el recorte nuevo |

## Riesgos

- La decisora explota errores de la predictora: copias que discrepan, verificación
  contra el simulador real, la decisora siempre se entrena en el simulador real.
- Cómputo de las estrategias evolutivas: del orden de un día por entrenamiento.
- Todo depende de la predictora: lo decide la medición de
  `docs/investigacion/06-matriz-virajes-mini-simulador.md`. Si falla, predictora
  neuronal pura con más datos.
