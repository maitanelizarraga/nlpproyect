| modelo | familia | representacion | bleu_val | bleu_test | bleu_test_std | bleu_test_beam | bleu_test_ic | cobertura_emb | epocas | n_semillas |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline: copiar el original | baseline | - | 26.36 | 26.47 | - | - | [25.12, 27.78] | - | - | 1 |
| Baseline: vecino más cercano (TF-IDF) | baseline | TF-IDF (dispersa) | 20.23 | 19.30 | - | - | [17.59, 20.80] | - | - | 1 |
| GRU+att, embeddings aleatorios | deep | Embeddings aleatorios | 17.73 | 16.38 | 0.39 | 16.27 | [14.00, 16.73] | - | 16.000 | 3 |
| GRU+att, Word2Vec propio congelado | deep | Word2Vec propio (E2) congelado | 19.58 | 18.18 | 0.33 | 18.11 | [16.75, 19.58] | 1.000 | 18.667 | 3 |
| GRU+att, Word2Vec propio fine-tuneado | deep | Word2Vec propio (E2) fine-tuneado | 19.80 | 18.76 | 0.54 | 19.31 | [16.90, 19.67] | 1.000 | 17.333 | 3 |
| GRU+att, spaCy congelado | deep | spaCy es_core_news_md congelado | 17.26 | 15.55 | 0.37 | 15.58 | [13.68, 16.07] | 0.961 | 12.667 | 3 |
| GRU+att, spaCy fine-tuneado | deep | spaCy es_core_news_md fine-tuneado | 17.83 | 16.69 | 0.38 | 16.52 | [14.87, 17.67] | 0.961 | 12.667 | 3 |
| GRU sin atención, Word2Vec propio fine-tuneado | deep | Word2Vec propio (E2) fine-tuneado | 16.37 | 14.53 | 0.34 | 13.37 | [11.75, 14.45] | 1.000 | 16.333 | 3 |
| GRU+att+copia, Word2Vec propio fine-tuneado | deep | Word2Vec propio (E2) fine-tuneado | 24.79 | 24.08 | 0.31 | 24.83 | [23.26, 26.36] | 1.000 | 15.333 | 3 |
| GRU+att, Word2Vec externo fine-tuneado | deep | Word2Vec propio + dataset externo fine-tuneado | 20.47 | 19.19 | 0.41 | 19.18 | [18.10, 20.99] | 1.000 | 17.667 | 3 |
| GRU+att, vocabulario ampliado, sin preentreno (control) | deep | Word2Vec propio (E2) fine-tuneado | 20.54 | 18.91 | 0.60 | 19.45 | [18.39, 21.09] | 0.935 | 17.667 | 3 |
| GRU+att, preentreno en dataset externo + fine-tuning | deep | Word2Vec propio (E2) fine-tuneado + preentreno externo | 20.30 | 19.00 | 0.05 | 19.16 | [17.73, 20.56] | 0.935 | 16.000 | 3 |