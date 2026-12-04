# Simplificacion: E3 (GRU) frente a E4 (Transformer), BLEU de test

| etapa | modelo | bleu_test | bleu_test_beam | n_test |
|---|---|---|---|---|
| E4 | Llama-3.1-8B-Instruct (few) | 29.90 | - | 615 |
| E4 | Llama-3.1-8B-Instruct (zero) | 27.49 | - | 615 |
| E3 | Baseline: copiar el original | 26.47 | - | 615 |
| E3 | GRU+att+copia, Word2Vec propio fine-tuneado | 24.08 | 24.83 | 615 |
| E3 | Baseline: vecino más cercano (TF-IDF) | 19.30 | - | 615 |
| E3 | GRU+att, Word2Vec externo fine-tuneado | 19.19 | 19.18 | 615 |
| E3 | GRU+att, preentreno en dataset externo + fine-tuning | 19.00 | 19.16 | 615 |
| E3 | GRU+att, vocabulario ampliado, sin preentreno (control) | 18.91 | 19.45 | 615 |
| E3 | GRU+att, Word2Vec propio fine-tuneado | 18.76 | 19.31 | 615 |
| E3 | GRU+att, Word2Vec propio congelado | 18.18 | 18.11 | 615 |
| E3 | GRU+att, spaCy fine-tuneado | 16.69 | 16.52 | 615 |
| E3 | GRU+att, embeddings aleatorios | 16.38 | 16.27 | 615 |
| E3 | GRU+att, spaCy congelado | 15.55 | 15.58 | 615 |
| E3 | GRU sin atención, Word2Vec propio fine-tuneado | 14.53 | 13.37 | 615 |

Ojo: si n_test de la E4 es menor que el de la E3, la comparacion no es sobre los mismos textos. Comprobad tambien que el BLEU de la E4 se calcula igual que el de la E3 (mayusculas, tokenizacion).
