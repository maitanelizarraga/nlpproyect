# Tablas del E3 (generadas el 2026-12-04 03:26)

## Fase 1 · palabras complejas (test; deep = media de semillas)

| modelo | accuracy | precision | recall | f1 | f1_std | f1_ic95_s0 | f1_val | hiperparametros |
|---|---|---|---|---|---|---|---|---|
| Baseline: etiqueta mayoritaria por lema | 0.805 | 0.738 | 0.625 | 0.677 | - | [0.671, 0.684] | 0.685 | - |
| Baseline: todo complejo | 0.328 | 0.328 | 1.000 | 0.494 | - | [0.488, 0.499] | 0.495 | - |
| BoW + Regresión logística · rasgos base | 0.815 | 0.684 | 0.810 | 0.742 | - | [0.736, 0.747] | 0.749 | ventana=2, C=1.0, class_weight=balanced |
| BoW + Regresión logística · rasgos base + datos externos | 0.812 | 0.680 | 0.808 | 0.738 | - | [0.732, 0.744] | 0.745 | ventana=2, C=1.0, class_weight=balanced; +34456 tokens externos |
| BoW + Regresión logística · rasgos extendido | 0.817 | 0.686 | 0.813 | 0.744 | - | [0.738, 0.750] | 0.750 | ventana=2, C=1.0, class_weight=balanced |
| BoW + Regresión logística · rasgos extendido + datos externos | 0.813 | 0.680 | 0.811 | 0.740 | - | [0.734, 0.745] | 0.745 | ventana=2, C=1.0, class_weight=balanced; +34456 tokens externos |
| TF-IDF + SVM lineal · rasgos base | 0.813 | 0.676 | 0.828 | 0.744 | - | [0.738, 0.749] | 0.751 | ventana=2, C=0.1, class_weight=balanced |
| TF-IDF + SVM lineal · rasgos base + datos externos | 0.811 | 0.671 | 0.829 | 0.742 | - | [0.736, 0.747] | 0.747 | ventana=2, C=0.1, class_weight=balanced; +34456 tokens externos |
| TF-IDF + SVM lineal · rasgos extendido | 0.814 | 0.676 | 0.833 | 0.746 | - | [0.741, 0.751] | 0.750 | ventana=2, C=0.1, class_weight=balanced |
| TF-IDF + SVM lineal · rasgos extendido + datos externos | 0.813 | 0.674 | 0.833 | 0.745 | - | [0.739, 0.750] | 0.747 | ventana=2, C=0.1, class_weight=balanced; +34456 tokens externos |
| BiGRU, embeddings aleatorios | 0.809 | 0.681 | 0.791 | 0.731 | 0.007 | [0.717, 0.728] | 0.738 | umbral=0.40, épocas=14, semillas=3 |
| BiGRU, Word2Vec propio congelado | 0.807 | 0.674 | 0.792 | 0.728 | 0.005 | [0.726, 0.737] | 0.736 | umbral=0.45, épocas=15, semillas=3 |
| BiGRU, Word2Vec propio fine-tuneado | 0.821 | 0.702 | 0.790 | 0.743 | 0.004 | [0.733, 0.744] | 0.749 | umbral=0.40, épocas=13, semillas=3 |
| BiGRU, spaCy congelado | 0.811 | 0.683 | 0.792 | 0.733 | 0.004 | [0.731, 0.742] | 0.741 | umbral=0.40, épocas=13, semillas=3 |
| BiGRU, spaCy fine-tuneado | 0.822 | 0.703 | 0.792 | 0.744 | 0.002 | [0.740, 0.750] | 0.750 | umbral=0.40, épocas=10, semillas=3 |
| BiGRU+autoatención, Word2Vec propio fine-tuneado | 0.821 | 0.706 | 0.781 | 0.742 | 0.007 | [0.739, 0.750] | 0.746 | umbral=0.45, épocas=12, semillas=3 |
| BiGRU+autoatención+POS, Word2Vec propio fine-tuneado | 0.828 | 0.717 | 0.782 | 0.748 | 0.005 | [0.745, 0.757] | 0.753 | umbral=0.40, épocas=12, semillas=3 |
| BiGRU, Word2Vec externo fine-tuneado | 0.820 | 0.697 | 0.795 | 0.743 | 0.003 | [0.733, 0.744] | 0.749 | umbral=0.40, épocas=13, semillas=3 |
| BiGRU, vocabulario ampliado, sin preentreno (control) | 0.821 | 0.706 | 0.779 | 0.741 | 0.003 | [0.732, 0.743] | 0.746 | umbral=0.45, épocas=9, semillas=3 |
| BiGRU, preentreno en dataset externo + fine-tuning | 0.822 | 0.702 | 0.796 | 0.746 | 0.002 | [0.738, 0.749] | 0.751 | umbral=0.40, épocas=12, semillas=3 |
| BERTIN congelado (solo capa lineal) | 0.757 | 0.604 | 0.757 | 0.672 | 0.001 | [0.667, 0.679] | 0.670 | umbral=0.35, épocas=3, semillas=3 |
| BERTIN fine-tuneado | 0.845 | 0.744 | 0.803 | 0.772 | 0.001 | [0.768, 0.779] | 0.780 | umbral=0.40, épocas=3, semillas=3 |

## Fase 1 · mejor combinacion de la rejilla shallow (F1 en validacion)

| modelo | rasgos | ventana | C | class_weight | f1_val |
|---|---|---|---|---|---|
| BoW + Regresión logística | base | 2 | 1.000 | balanced | 0.749 |
| BoW + Regresión logística | extendido | 2 | 1.000 | balanced | 0.750 |
| TF-IDF + SVM lineal | base | 2 | 0.100 | balanced | 0.751 |
| TF-IDF + SVM lineal | extendido | 2 | 0.100 | balanced | 0.750 |

## Fase 3 · simplificacion (BLEU, 0-100)

| modelo | bleu_val | bleu_test | bleu_test_std | bleu_test_beam | bleu_test_ic | cobertura_emb | epocas | n_semillas | hiperparametros |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: copiar el original | 26.36 | 26.47 | - | - | [25.12, 27.78] | - | - | 1 | - |
| Baseline: vecino más cercano (TF-IDF) | 20.23 | 19.30 | - | - | [17.59, 20.80] | - | - | 1 | - |
| GRU+att, embeddings aleatorios | 17.73 | 16.38 | 0.393 | 16.27 | [14.00, 16.73] | - | 16 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, Word2Vec propio congelado | 19.58 | 18.18 | 0.326 | 18.11 | [16.75, 19.58] | 1.000 | 18.67 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, Word2Vec propio fine-tuneado | 19.80 | 18.76 | 0.544 | 19.31 | [16.90, 19.67] | 1.000 | 17.33 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, spaCy congelado | 17.26 | 15.55 | 0.368 | 15.58 | [13.68, 16.07] | 0.961 | 12.67 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, spaCy fine-tuneado | 17.83 | 16.69 | 0.379 | 16.52 | [14.87, 17.67] | 0.961 | 12.67 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU sin atención, Word2Vec propio fine-tuneado | 16.37 | 14.53 | 0.345 | 13.37 | [11.75, 14.45] | 1.000 | 16.33 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att+copia, Word2Vec propio fine-tuneado | 24.79 | 24.08 | 0.309 | 24.83 | [23.26, 26.36] | 1.000 | 15.33 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, Word2Vec externo fine-tuneado | 20.47 | 19.19 | 0.410 | 19.18 | [18.10, 20.99] | 1.000 | 17.67 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, vocabulario ampliado, sin preentreno (control) | 20.54 | 18.91 | 0.597 | 19.45 | [18.39, 21.09] | 0.935 | 17.67 | 3 | hidden=512, dropout=0.3, lr=0.001 |
| GRU+att, preentreno en dataset externo + fine-tuning | 20.30 | 19.00 | 0.047 | 19.16 | [17.73, 20.56] | 0.935 | 16 | 3 | hidden=512, dropout=0.3, lr=0.001 |

## Fase 3 · propiedades de las salidas (test)

| sistema | palabras_media | ratio_longitud_vs_ref | trigramas_repetidos_pct | cifras_conservadas_pct | entidades_conservadas_pct |
|---|---|---|---|---|---|
| Baseline: copiar el original | 66.50 | 1.070 | 1.150 | 100.00 | 100.00 |
| Baseline: vecino más cercano (TF-IDF) | 66.30 | 1.110 | 1.560 | 36.20 | 37.50 |
| GRU+att, embeddings aleatorios | 52.40 | 0.900 | 0.000 | 20.80 | 33.00 |
| GRU+att, Word2Vec propio congelado | 55.50 | 0.920 | 0.000 | 30.80 | 39.40 |
| GRU+att, Word2Vec propio fine-tuneado | 56.30 | 0.940 | 0.000 | 33.10 | 36.80 |
| GRU+att, spaCy congelado | 53.00 | 0.910 | 0.000 | 22.50 | 30.80 |
| GRU+att, spaCy fine-tuneado | 55.10 | 0.950 | 0.000 | 23.60 | 31.60 |
| GRU sin atención, Word2Vec propio fine-tuneado | 46.10 | 0.790 | 0.000 | 18.40 | 26.90 |
| GRU+att+copia, Word2Vec propio fine-tuneado | 58.50 | 0.980 | 0.000 | 67.00 | 63.00 |
| GRU+att, Word2Vec externo fine-tuneado | 57.70 | 0.960 | 0.000 | 33.90 | 39.10 |
| GRU+att, vocabulario ampliado, sin preentreno (control) | 60.10 | 0.980 | 0.000 | 32.90 | 37.50 |
| GRU+att, preentreno en dataset externo + fine-tuning | 58.90 | 0.990 | 0.000 | 30.50 | 39.40 |
| Referencia (GPT-3.5 del corpus) | 64.80 | 1.000 | 1.200 | 83.80 | 65.80 |

## Fase 3 · busqueda de hiperparametros del seq2seq (loss de validacion)

| hidden | dropout | lr | loss_val | epocas |
|---|---|---|---|---|
| 512 | 0.300 | 0.001 | 3.12 | 6 |
| 512 | 0.500 | 0.001 | 3.28 | 6 |
| 256 | 0.300 | 0.001 | 3.33 | 6 |
| 512 | 0.300 | 0.001 | 3.48 | 6 |
| 256 | 0.500 | 0.001 | 3.50 | 6 |
| 512 | 0.500 | 0.001 | 3.65 | 6 |
| 256 | 0.300 | 0.001 | 3.83 | 6 |
| 256 | 0.500 | 0.001 | 4.00 | 6 |
