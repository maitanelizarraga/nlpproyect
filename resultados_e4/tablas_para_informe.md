# Tablas de la E4 (generadas el 2026-12-04 03:26)

## Simplificacion con Llama 3.1 (test)

| modelo | familia | representacion | bleu_val | bleu_test | cifras_pct | entidades_pct | palabras_media | n_val | n_test |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (zero) | Transformer (decoder-only) | prompt | 28.58 | 27.49 | 88.48 | 69.19 | 56.51 | 100 | 615 |
| Llama-3.1-8B-Instruct (few) | Transformer (decoder-only) | prompt + 3 ejemplos | 32.34 | 29.90 | 74.35 | 63.93 | 59.36 | 100 | 615 |

## Resumen con mT5 frente a la linea base de primera frase (test)

| modelo | tarea | n_textos | palabras_resumen_media | ratio_resumen_original | cifras_inventadas_pct | cobertura_cifras_pct | entidades_conservadas_pct | entidades_inventadas_pct | extractividad_pct | legibilidad_original | legibilidad_resumen |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mT5_multilingual_XLSum (zero-shot) | resumen | 615 | 21.99 | 0.370 | 21.59 | 9.03 | 22.28 | 65.87 | 16.46 | 38.77 | 61.22 |
| Linea base: primera frase del original | resumen | 615 | 39.90 | 0.657 | 0.000 | 66.88 | 62.59 | 0.624 | 100.00 | 38.77 | 39.55 |

## Analisis de modelos candidatos para otra tarea

| modelo | tarea | encaja | decision |
|---|---|---|---|
| mT5 multilingue para resumen | Resumen abstractivo | Si: es de otra tarea (resumen) y otra arquitectura (encoder-decoder) que Llama, y funciona en espanol sin entrenarlo. | ELEGIDO: se usa en esta entrega. |
| Llama 3.1 8B Instruct | Generacion de texto | Si, pero ya se usa en la Parte 1 para simplificar. | Descartado para la Parte 3 (ya cubierto en la Parte 1). |
| Embeddings multilingues de frases | Representacion semantica / busqueda por similitud | Si, para la Fase 2, pero no genera texto. | Candidato para la Fase 2 (trabajo complementario). |
| NER en espanol | Reconocimiento de entidades | Parcial: detecta entidades genericas, pero no importes ni fechas juridicas. | Descartado: no aporta sobre spaCy. |
