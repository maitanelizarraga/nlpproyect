"""
E4 - Parte 3: otro modelo (mT5) para OTRA tarea (resumen) con nuestro dataset.

Modelo: csebuetnlp/mT5_multilingual_XLSum -> un mT5 (encoder-decoder, arquitectura distinta de Llama, que es
decoder-only) ya ajustado para RESUMEN abstractivo en varios idiomas, entre ellos el espanol.

Tarea: resumir cada texto juridico/administrativo en una frase. Es distinta de la simplificacion (Parte 1):
simplificar reescribe TODO el texto con palabras mas sencillas; resumir lo ACORTA quedandose con lo esencial.

No se entrena (el dataset no tiene resumenes de referencia, solo versiones simplificadas): se usa el modelo
tal cual, "zero-shot". Por eso no hay BLEU/ROUGE contra una referencia; se evalua con:
  - metricas de fidelidad (cifras inventadas, entidades inventadas) y de compresion;
  - una LINEA BASE sencilla (la primera frase del original) para comparar;
  - una hoja CSV para evaluacion humana de una muestra.
"""
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

# Carpeta de resultados de la E4. El orquestador (main.py) la cambia con E4_SALIDA en la prueba de humo.
SALIDA_E4 = Path(os.environ.get("E4_SALIDA", "resultados_e4"))

MODELO_RESUMEN = "csebuetnlp/mT5_multilingual_XLSum"


# --------------------------------------------------------------------------------------------------
# 1. Tabla de analisis de modelos candidatos (parte "Analizar" del enunciado)
# --------------------------------------------------------------------------------------------------
COLUMNAS_ANALISIS = ["modelo", "id_huggingface", "tarea", "que_aporta_al_proyecto", "encaja", "limitaciones", "decision"]


def tabla_analisis_modelos():
    """Tabla con 4 candidatos. Antes de entregar, comprobad en el Hub que cada id existe y anotad tamano y licencia
    (aqui no se afirman para no dar datos sin verificar)."""
    filas = [
        {"modelo": "mT5 multilingue para resumen", "id_huggingface": "csebuetnlp/mT5_multilingual_XLSum",
         "tarea": "Resumen abstractivo",
         "que_aporta_al_proyecto": "Resume cada texto en una frase y permite ver que informacion se conserva al acortar.",
         "encaja": "Si: es de otra tarea (resumen) y otra arquitectura (encoder-decoder) que Llama, "
                   "y funciona en espanol sin entrenarlo.",
         "limitaciones": "Entrenado con noticias, no con texto juridico; nuestros textos son cortos (~72 palabras); "
                         "puede perder o inventar cifras.",
         "decision": "ELEGIDO: se usa en esta entrega."},
        {"modelo": "Llama 3.1 8B Instruct", "id_huggingface": "meta-llama/Llama-3.1-8B-Instruct",
         "tarea": "Generacion de texto",
         "que_aporta_al_proyecto": "Reescribe el texto en lenguaje claro o genera fichas estructuradas.",
         "encaja": "Si, pero ya se usa en la Parte 1 para simplificar.",
         "limitaciones": "Repetirlo aqui no anade otra arquitectura; exige GPU (4 bits) y licencia aceptada.",
         "decision": "Descartado para la Parte 3 (ya cubierto en la Parte 1)."},
        {"modelo": "Embeddings multilingues de frases", "id_huggingface": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
         "tarea": "Representacion semantica / busqueda por similitud",
         "que_aporta_al_proyecto": "Relaciona un termino complejo con su definicion del DPEJ (Fase 2, pendiente de la E3).",
         "encaja": "Si, para la Fase 2, pero no genera texto.",
         "limitaciones": "Necesita las definiciones del DPEJ preparadas; no resume ni genera.",
         "decision": "Candidato para la Fase 2 (trabajo complementario)."},
        {"modelo": "NER en espanol", "id_huggingface": "PlanTL-GOB-ES/roberta-base-bne-capitel-ner",
         "tarea": "Reconocimiento de entidades",
         "que_aporta_al_proyecto": "Extrae personas, lugares y organizaciones.",
         "encaja": "Parcial: detecta entidades genericas, pero no importes ni fechas juridicas.",
         "limitaciones": "Ya tenemos entidades con spaCy desde la E2; no aporta una tarea nueva.",
         "decision": "Descartado: no aporta sobre spaCy."},
    ]
    return pd.DataFrame(filas, columns=COLUMNAS_ANALISIS)


# --------------------------------------------------------------------------------------------------
# 2. Carga del modelo y generacion
# --------------------------------------------------------------------------------------------------
def _limpiar(texto):
    """Preprocesado recomendado por el autor del modelo: quitar saltos de linea y espacios repetidos."""
    return re.sub(r"\s+", " ", re.sub(r"\n+", " ", str(texto).strip()))


def cargar_mt5(nombre=MODELO_RESUMEN):
    """Carga tokenizador y modelo. Se deja en fp32 a proposito: mT5 da valores NaN con fp16.
    Es un modelo de unos 580M de parametros, asi que cabe sin problemas en una T4."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained(nombre)
    model = AutoModelForSeq2SeqLM.from_pretrained(nombre)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("[Resumen] AVISO: sin GPU, la generacion sera lenta. Usa --n-resumen para limitar los textos.")
    return tok, model.to(dev).eval(), dev


def resumir(tok, model, dev, textos, batch_size=16, max_length=84, num_beams=4):
    """Resume cada texto. Parametros de generacion: los del ejemplo del autor del modelo (beam search de 4 y
    bloqueo de bigramas repetidos). Es determinista: el mismo texto da siempre el mismo resumen."""
    import torch
    from tqdm import tqdm
    salidas = []
    for ini in tqdm(range(0, len(textos), batch_size), desc="resumiendo"):
        lote = [_limpiar(t) for t in textos[ini:ini + batch_size]]
        enc = tok(lote, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, max_length=max_length, no_repeat_ngram_size=2, num_beams=num_beams)
        salidas += [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False)]
    return salidas


def primera_frase(texto):
    """LINEA BASE: la primera frase del original (el 'lead-1' clasico en resumen). Si mT5 no supera esto,
    el modelo no aporta nada sobre cortar el texto."""
    return re.split(r"(?<=[.!?])\s+", _limpiar(texto), maxsplit=1)[0]


# --------------------------------------------------------------------------------------------------
# 3. Metricas
# --------------------------------------------------------------------------------------------------
def _numeros(texto):
    """Cifras de un texto: 22,7 / 750 / 2024 / 1.500..."""
    return set(re.findall(r"\d+(?:[.,]\d+)*", texto))


def _media(valores):
    """Media ignorando NaN (sin aviso si no hay ningun valor, p. ej. si falta pyphen)."""
    v = [x for x in valores if x == x]
    return float(np.mean(v)) if v else float("nan")


def szigriszt(texto):
    """Legibilidad Szigriszt-Pazos (INFLESZ): mas alto = mas facil de leer. Necesita 'pip install pyphen' para
    contar silabas; sin esa libreria devuelve NaN."""
    try:
        import pyphen
    except ImportError:
        return float("nan")
    dic = pyphen.Pyphen(lang="es")
    palabras = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+", texto or "")
    if not palabras:
        return float("nan")
    frases = max(1, len(re.findall(r"[.!?]+", texto)))
    silabas = sum(len(dic.inserted(p).split("-")) for p in palabras)
    return 206.835 - 62.3 * silabas / len(palabras) - len(palabras) / frases


def _trigramas(texto):
    p = re.findall(r"\w+", texto.lower())
    return [tuple(p[i:i + 3]) for i in range(len(p) - 2)]


def evaluar_resumenes(fuentes, resumenes, nlp):
    """Metricas automaticas de un conjunto de resumenes (son orientativas; no sustituyen a la evaluacion humana):
       - palabras_resumen_media, ratio_resumen_original: cuanto acorta.
       - cifras_inventadas_pct: cifras del resumen que NO estan en el original (alucinacion).
       - cobertura_cifras_pct: cifras del original que el resumen conserva (al resumir es normal que baje).
       - entidades_conservadas_pct: entidades del original que aparecen en el resumen.
       - entidades_inventadas_pct: entidades del resumen que NO aparecen en el original (alucinacion).
       - extractividad_pct: % de grupos de 3 palabras del resumen que ya estaban en el original
         (100 = solo copia; bajo = reescribe).
       - legibilidad (Szigriszt-Pazos) del original y del resumen."""
    n_res = n_inv = n_orig = n_cub = 0
    e_orig = e_cons = e_res = e_inv = 0
    t_tot = t_ok = 0
    pal, ratio, leg_o, leg_r = [], [], [], []

    docs_src = list(nlp.pipe(fuentes, batch_size=32))
    docs_res = list(nlp.pipe(resumenes, batch_size=32))
    for src, res, d_src, d_res in zip(fuentes, resumenes, docs_src, docs_res):
        ns, nr = _numeros(src), _numeros(res)
        n_res += len(nr); n_inv += len(nr - ns)
        n_orig += len(ns); n_cub += len(ns & nr)

        rl, sl = res.lower(), src.lower()
        ents_src = {e.text.lower() for e in d_src.ents}
        ents_res = {e.text.lower() for e in d_res.ents}
        e_orig += len(ents_src); e_cons += sum(e in rl for e in ents_src)
        e_res += len(ents_res); e_inv += sum(e not in sl for e in ents_res)

        tg, tg_src = _trigramas(res), set(_trigramas(src))
        t_tot += len(tg); t_ok += sum(t in tg_src for t in tg)

        pal.append(len(res.split()))
        ratio.append(len(res.split()) / max(1, len(src.split())))
        leg_o.append(szigriszt(src)); leg_r.append(szigriszt(res))

    pct = lambda a, b: 100 * a / b if b else float("nan")
    return {
        "palabras_resumen_media": float(np.mean(pal)),
        "ratio_resumen_original": float(np.mean(ratio)),
        "cifras_inventadas_pct": pct(n_inv, n_res),
        "cobertura_cifras_pct": pct(n_cub, n_orig),
        "entidades_conservadas_pct": pct(e_cons, e_orig),
        "entidades_inventadas_pct": pct(e_inv, e_res),
        "extractividad_pct": pct(t_ok, t_tot),
        "legibilidad_original": _media(leg_o),
        "legibilidad_resumen": _media(leg_r),
    }


COLUMNAS_RESUMEN = ["modelo", "tarea", "n_textos", "palabras_resumen_media", "ratio_resumen_original",
                    "cifras_inventadas_pct", "cobertura_cifras_pct", "entidades_conservadas_pct",
                    "entidades_inventadas_pct", "extractividad_pct", "legibilidad_original", "legibilidad_resumen"]


# --------------------------------------------------------------------------------------------------
# 4. Ejecucion
# --------------------------------------------------------------------------------------------------
def ejecutar_resumen_mt5(test, nlp, n=0, n_humana=30, batch_size=16, modelo=MODELO_RESUMEN, semilla=123):
    """Resume los textos de test con mT5 y con la linea base, evalua las dos y guarda:
       resumenes_mt5.csv               -> original, resumen mT5, resumen de la linea base y la simplificacion de referencia
       evaluacion_humana_resumenes.csv -> hoja para puntuar a mano una muestra (fidelidad/claridad/utilidad 1-5)
    n = 0 usa todo el test. Devuelve las filas de resultados (mT5 y linea base)."""
    SALIDA_E4.mkdir(parents=True, exist_ok=True)
    sub = test.head(n) if n else test
    fuentes = sub["question"].astype(str).tolist()
    print(f"[Resumen] {len(fuentes)} textos de test con {modelo}")

    tok, model, dev = cargar_mt5(modelo)
    res_mt5 = resumir(tok, model, dev, fuentes, batch_size=batch_size)
    res_base = [primera_frase(t) for t in fuentes]

    pd.DataFrame({"document_id": sub["document_id"].astype(str).values, "original": fuentes,
                  "resumen_mt5": res_mt5, "resumen_primera_frase": res_base,
                  "simplificado_referencia": sub["answer"].astype(str).values}
                 ).to_csv(SALIDA_E4 / "resumenes_mt5.csv", index=False, encoding="utf-8-sig")

    # Hoja de evaluacion humana: muestra fija (semilla) para que las dos evaluadoras puntuen lo mismo
    rng = np.random.RandomState(semilla)
    idx = sorted(rng.choice(len(fuentes), size=min(n_humana, len(fuentes)), replace=False))
    pd.DataFrame({"document_id": [str(sub["document_id"].iloc[i]) for i in idx],
                  "original": [fuentes[i] for i in idx], "resumen_mt5": [res_mt5[i] for i in idx],
                  "fidelidad_1_5": "", "claridad_1_5": "", "utilidad_1_5": "", "comentarios": ""}
                 ).to_csv(SALIDA_E4 / "evaluacion_humana_resumenes.csv", index=False, encoding="utf-8-sig")

    filas = []
    for nombre, salidas in ((f"{modelo.split('/')[-1]} (zero-shot)", res_mt5),
                            ("Linea base: primera frase del original", res_base)):
        fila = {"modelo": nombre, "tarea": "resumen", "n_textos": len(fuentes)}
        fila.update(evaluar_resumenes(fuentes, salidas, nlp))
        filas.append(fila)
        print(f"[Resumen] {nombre}: " + " | ".join(
            f"{k}={v:.1f}" for k, v in fila.items() if isinstance(v, float) and v == v))
    return filas