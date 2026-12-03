"""Pipeline completo del proyecto (E2 + E3 + E4) en un solo archivo.

    python main.py                          # TODO (lo recomendado): entorno + E2 + humo + E3 + E4 + resumen + verificacion
    python main.py --saltar e4 resumen      # sin las partes de Transformers (E4)
    python main.py --sin-bert               # sin BERTIN (si no hay GPU)
    python main.py --etapa e4 --modos lora  # una sola etapa: e2 | e3 | e4 | resumen | verificar

Que hace "todo", en orden. Cada etapa se ejecuta en un proceso aparte: asi se libera la memoria de la GPU entre
una y otra y, si una falla, se aborta ahi y no horas despues.
  0. Comprueba el entorno (librerias, modelo de spaCy, GPU, acceso a Hugging Face para Llama).
  1. E2: si no hay E2 guardado, o es el antiguo (con el prefijo del prompt), lo regenera. Si esta bien, lo reutiliza.
  2. Archiva resultados_e3/ y resultados_e4/ anteriores (resultados_*_antiguo_<fecha>/) para no mezclar ejecuciones.
  3. PRUEBA DE HUMO de cada etapa (pocos textos) en carpetas temporales. Detecta errores en minutos, por ejemplo
     que Llama no tiene acceso concedido, y no tras horas de entrenamiento.
  4. Etapas reales:
       e3      -> Fase 1 (palabras complejas) y Fase 3 (GRU seq2seq): 3 semillas, beam search, busqueda de
                  hiperparametros y dataset externo si esta conectado.                          -> resultados_e3/
       e4      -> Fase 3 con Transformer: Llama 3.1 (zero-shot, few-shot y opcionalmente QLoRA). -> resultados_e4/
       resumen -> Parte 3 del enunciado: mT5 para resumen + tabla de analisis de modelos.        -> resultados_e4/
  5. Verifica que los resultados son coherentes (columnas, filas esperadas, 615 textos de test...).
  6. Genera las tablas listas para pegar en la memoria (tablas_para_informe.md), la comparacion E3 vs E4
     (comparacion_e3_e4.md) y ejecucion.json (ajustes, versiones y tiempos).
"""
import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent
os.chdir(RAIZ)                      # config.py usa rutas relativas
sys.path.insert(0, str(RAIZ))

from config import CARPETA_SALIDA, ARCHIVO_EXTERNO, SEMILLAS, BEAM   # noqa: E402

E3, E3_HUMO = Path("resultados_e3"), Path("resultados_e3_rapido")
E4, E4_HUMO = Path("resultados_e4"), Path("resultados_e4_rapido")
PY = sys.executable
TIEMPOS = {}

# Columnas (y orden) de las tablas de la E4
COLUMNAS_E4 = ["modelo", "familia", "representacion", "bleu_val", "bleu_test", "cifras_pct",
               "entidades_pct", "palabras_media", "n_val", "n_test"]


# ======================================================================================================
# A. ETAPAS (lo que ejecuta cada proceso)
# ======================================================================================================
def pipeline_e2():
    """E2: procesamiento y representacion de datos (spaCy, BoW, TF-IDF, Word2Vec, RoBERTa)."""
    from data_loader import cargar_dataset, split_dataset
    from nlp_processor import cargar_spacy, procesar_textos
    from vectorizacion_clasica import crear_bag_of_words, crear_tfidf
    from modelo_word2vec import (entrenar_word2vec, analizar_palabras_desconocidas,
                                 analizar_oov_preentrenado, vectorizar_documentos_w2v)
    from modelo_roberta import generar_embeddings_contextuales
    from exportador import exportar_corpus

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    df = cargar_dataset()
    train_df, val_df, test_df = split_dataset(df)

    nlp = cargar_spacy()
    df_p = procesar_textos(df, nlp)                  # tokeniza, separa en oraciones, lemas y entidades

    # Particion de cada documento (queda guardada en CSV/JSONL)
    df_p["split"] = "train"
    df_p.loc[df_p["document_id"].isin(val_df["document_id"]), "split"] = "validation"
    df_p.loc[df_p["document_id"].isin(test_df["document_id"]), "split"] = "test"
    train_p, val_p, test_p = (df_p[df_p["split"] == s].copy() for s in ("train", "validation", "test"))

    # Representaciones clasicas (ajustadas solo con train)
    t_train, t_val, t_test = (p["question"].astype(str).tolist() for p in (train_p, val_p, test_p))
    crear_bag_of_words(t_train, t_test, t_val)
    crear_tfidf(t_train, t_test, t_val)

    # Embeddings estaticos (Word2Vec propio, solo con train) y contextuales (RoBERTa)
    w2v = entrenar_word2vec(train_p)
    analizar_oov_preentrenado(df_p, nlp)
    analizar_palabras_desconocidas(df_p, w2v)
    vectorizar_documentos_w2v(df_p, w2v)
    generar_embeddings_contextuales(df_p)

    exportar_corpus(df_p)


def cargar_e2_guardado():
    """Recupera lo que el E2 ya guardo (corpus, Word2Vec) sin recalcularlo. Lo usan E3, E4 y resumen."""
    from gensim.models import Word2Vec
    from data_loader import tiene_prefijo, reparar_prefijo_procesado
    from nlp_processor import cargar_spacy
    from modelo_word2vec import entrenar_word2vec
    from exportador import cargar_corpus_exportado

    print("\n--- Cargando resultados del E2 ya guardados ---")
    df = cargar_corpus_exportado()
    if tiene_prefijo(df):
        # E2 guardado anterior a la correccion de datos: se quita el prefijo sin repetir spaCy y se reentrena
        # el Word2Vec (rapido), porque su vocabulario incluia ese prefijo.
        df, n = reparar_prefijo_procesado(df)
        print(f"[correccion de datos] prefijo del prompt eliminado en {n} textos. Se reentrena el Word2Vec.")
        w2v = entrenar_word2vec(df[df["split"] == "train"])
    else:
        w2v = Word2Vec.load(str(CARPETA_SALIDA / "word2vec_juridico.model"))
    return df, cargar_spacy(), w2v


def _particiones(df):
    return tuple(df[df["split"] == s].reset_index(drop=True) for s in ("train", "validation", "test"))


def externo_conectado():
    if not Path(ARCHIVO_EXTERNO).exists():
        return False
    from preentreno import cargar_dataset_externo
    return cargar_dataset_externo() is not None


def pipeline_e3(df, nlp, w2v, args):
    """E3: Fase 1 (palabras complejas, clasificacion) y Fase 3 (simplificacion con GRU seq2seq, BLEU), con
    varias semillas, analisis de errores y, si esta conectado, preentrenamiento con un dataset externo."""
    from exportador import exportar_tabla
    from data_loader import tiene_prefijo
    if tiene_prefijo(df):
        raise SystemExit("El corpus aun contiene el prefijo del prompt. Ejecuta primero: python main.py --etapa e2")
    train, val, test = _particiones(df)
    epocas, sufijo = None, ""
    semillas = SEMILLAS[:max(1, min(args.semillas, len(SEMILLAS)))]
    if args.rapido:                      # prueba de humo: subconjunto pequeno, 2 epocas y 1 semilla
        train, val, test, epocas, sufijo = train.head(200), val.head(60), test.head(60), 2, "_rapido"
        semillas = semillas[:1]

    externo = None
    usar_externo = (not args.sin_externo) and externo_conectado()
    if not args.sin_externo and not usar_externo:
        print(f"[E3] AVISO: no se encuentra {ARCHIVO_EXTERNO}; se omiten las variantes con dataset externo.")
    if usar_externo:
        from preentreno import preparar_externo
        externo = preparar_externo(nlp, df, train)
    opc = {"semillas": semillas, "beam": args.beam, "buscar_hp": not args.sin_hp, "externo": externo}
    print(f"\n[E3] semillas={semillas} | beam={args.beam or 'no'} | busqueda HP={not args.sin_hp} | "
          f"dataset externo={'si' if externo else 'no'}")

    if args.fase in ("1", "todo"):
        from tecnicismos import ejecutar_fase1
        res = ejecutar_fase1(train, val, test, w2v, nlp, con_deep=not args.sin_deep, con_bert=not args.sin_bert,
                             epocas=epocas, variantes=args.variantes, opc=opc)
        exportar_tabla(pd.DataFrame(res), "tabla_fase1_tecnicismos",
                       ["modelo", "familia", "representacion", "accuracy", "precision", "recall", "f1", "f1_std",
                        "f1_ic95_s0", "f1_val", "n_semillas", "hiperparametros"], sufijo)
    if args.fase in ("3", "todo"):
        from simplificacion import ejecutar_fase3
        res = ejecutar_fase3(train, val, test, w2v, nlp, con_deep=not args.sin_deep, epocas=epocas,
                             variantes=args.variantes, opc=opc)
        exportar_tabla(pd.DataFrame(res), "tabla_fase3_simplificacion",
                       ["modelo", "familia", "representacion", "bleu_val", "bleu_test", "bleu_test_std",
                        "bleu_test_beam", "bleu_test_ic", "cobertura_emb", "epocas", "n_semillas"], sufijo)


def carpeta_e4():
    c = Path(os.environ.get("E4_SALIDA", "resultados_e4"))
    c.mkdir(parents=True, exist_ok=True)
    return c


def pipeline_e4(df, nlp, args):
    """E4: Fase 3 con un Transformer (Llama 3.1). Modos: zero-shot, few-shot y fine-tuning QLoRA."""
    from data_loader import tiene_prefijo
    if tiene_prefijo(df):
        raise SystemExit("El corpus aun contiene el prefijo del prompt. Ejecuta primero: python main.py --etapa e2")
    train, val, test = _particiones(df)
    n_val, n_test, n_train = (8, 8, 40) if args.rapido else (args.n_val, args.n_test, args.n_train)

    from transformer_simplificacion import ejecutar_fase3_transformer
    res = ejecutar_fase3_transformer(train, val, test, nlp, modos=args.modos, n_val=n_val, n_test=n_test,
                                     n_train=n_train, epocas_lora=args.epocas_lora, batch_gen=args.batch_gen,
                                     cuantizar=not args.sin_cuant, semilla=SEMILLAS[0], modelo_hf=args.modelo_hf)
    pd.DataFrame(res)[COLUMNAS_E4].to_csv(carpeta_e4() / "tabla_fase3_transformer.csv", index=False)


def pipeline_resumen(df, nlp, args):
    """Parte 3 del enunciado: tabla de analisis de modelos + resumen con mT5 (con linea base de primera frase)."""
    from data_loader import tiene_prefijo
    if tiene_prefijo(df):
        raise SystemExit("El corpus aun contiene el prefijo del prompt. Ejecuta primero: python main.py --etapa e2")
    _, _, test = _particiones(df)
    from resumen_mt5 import ejecutar_resumen_mt5, tabla_analisis_modelos, COLUMNAS_RESUMEN, COLUMNAS_ANALISIS
    tabla_analisis_modelos()[COLUMNAS_ANALISIS].to_csv(carpeta_e4() / "tabla_analisis_modelos.csv", index=False)
    res = ejecutar_resumen_mt5(test, nlp, n=8 if args.rapido else args.n_resumen, modelo=args.modelo_resumen)
    pd.DataFrame(res)[COLUMNAS_RESUMEN].to_csv(carpeta_e4() / "tabla_resumen_mt5.csv", index=False)


def ejecutar_etapa(args):
    """Ejecuta UNA etapa en este proceso (es lo que lanza el orquestador para cada paso)."""
    if args.rapido:                      # la prueba de humo de la E4 escribe en su carpeta temporal
        os.environ.setdefault("E4_SALIDA", str(E4_HUMO))
    if args.etapa == "e2":
        pipeline_e2()
    else:
        df, nlp, w2v = cargar_e2_guardado()
        if args.etapa == "e3":
            pipeline_e3(df, nlp, w2v, args)
        elif args.etapa == "e4":
            pipeline_e4(df, nlp, args)
        else:
            pipeline_resumen(df, nlp, args)
    print(f"\n¡Etapa {args.etapa} finalizada con éxito!")


# ======================================================================================================
# B. ORQUESTADOR (lo que hacia ejecutar_todo.py)
# ======================================================================================================
def paso(titulo):
    print("\n" + "=" * 100 + f"\n[todo] {titulo}\n" + "=" * 100, flush=True)


def correr(argumentos, env_extra=None, titulo=""):
    """Ejecuta 'python main.py <argumentos>' en un proceso aparte. Aborta si falla."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(env_extra or {}))
    t0 = time.time()
    print(f"[todo] $ python main.py {' '.join(argumentos)}", flush=True)
    r = subprocess.run([PY, str(Path(__file__).resolve()), *argumentos], env=env, cwd=RAIZ)
    TIEMPOS[titulo or " ".join(argumentos)] = round(time.time() - t0)
    if r.returncode != 0:
        sys.exit(f"\n[todo] ERROR: 'main.py {' '.join(argumentos)}' termino con codigo {r.returncode}. "
                 f"Revisa el mensaje de arriba. Nada mas se ha ejecutado.")


def etapas_activas(args):
    return [e for e in ("e3", "e4", "resumen") if e not in args.saltar]


def opciones(args, etapa, rapido):
    """Argumentos de linea de comandos para lanzar una etapa."""
    o = ["--etapa", etapa]
    if etapa == "e3":
        o += ["--fase", args.fase, "--semillas", str(args.semillas), "--beam", str(args.beam)]
        o += [f for f, on in (("--sin-bert", args.sin_bert), ("--sin-hp", args.sin_hp),
                              ("--sin-externo", args.sin_externo), ("--sin-deep", args.sin_deep)) if on]
        if args.variantes:
            o += ["--variantes", *args.variantes]
    elif etapa == "e4":
        o += ["--modos", *args.modos, "--modelo-hf", args.modelo_hf, "--n-val", str(args.n_val),
              "--n-test", str(args.n_test), "--n-train", str(args.n_train),
              "--epocas-lora", str(args.epocas_lora), "--batch-gen", str(args.batch_gen)]
        if args.sin_cuant:
            o.append("--sin-cuant")
    elif etapa == "resumen":
        o += ["--modelo-resumen", args.modelo_resumen, "--n-resumen", str(args.n_resumen)]
    if rapido:
        o.append("--rapido")
    return o


def comprobar_entorno(args, etapas):
    paso("0. Comprobando el entorno")
    libs = ["pandas", "numpy", "sklearn", "scipy", "joblib", "gensim", "spacy", "torch", "sacrebleu",
            "transformers", "tqdm"]
    if "e4" in etapas:
        libs += ["accelerate", "peft", "bitsandbytes"]
    if "resumen" in etapas:
        libs += ["sentencepiece"]
    faltan = []
    for m in libs:
        try:
            importlib.import_module(m)
        except Exception:
            faltan.append(m)
    if faltan:
        sys.exit(f"[todo] Faltan librerias: {', '.join(faltan)}. Instalalas con 'pip install {' '.join(faltan)}'")
    import spacy
    import torch
    from config import MODELO_SPACY
    if not spacy.util.is_package(MODELO_SPACY):
        sys.exit(f"[todo] Falta el modelo de spaCy. Instalalo: python -m spacy download {MODELO_SPACY}")
    gpu = torch.cuda.is_available()
    print(f"Python {platform.python_version()} | torch {torch.__version__} | GPU: "
          f"{torch.cuda.get_device_name(0) if gpu else 'NO (se usara CPU: puede tardar muchas horas)'}")
    if not gpu:
        print("[todo] AVISO: sin GPU, BERTIN y Llama son muy lentos. Considera --sin-bert y --saltar e4.")
    if "e4" in etapas:
        try:
            from huggingface_hub import get_token
            if get_token() is None:
                print("[todo] AVISO: no hay sesion de Hugging Face. Llama 3.1 es un modelo restringido: acepta su "
                      "licencia en la web del modelo y haz login (huggingface-cli login).")
        except Exception:
            pass
    try:
        importlib.import_module("pyphen")
    except Exception:
        print("[todo] AVISO: falta pyphen (pip install pyphen): la legibilidad del resumen saldra vacia.")


# ---------------------------------------------------------------- E2: reutilizar o regenerar
def e2_valido():
    ruta = CARPETA_SALIDA / "corpus_procesado.csv"
    if not ruta.exists():
        return False, "no hay corpus_procesado.csv"
    from data_loader import tiene_prefijo
    if tiene_prefijo(pd.read_csv(ruta, usecols=["question"])):
        return False, "el corpus guardado contiene el prefijo del prompt (E2 antiguo)"
    primera = json.loads(pd.read_csv(ruta, nrows=1)["procesado_original"].iloc[0])
    if not {"pos", "stop", "ent"} <= set(primera):
        return False, "al procesado le faltan pos/stop/ent"
    for f in ["word2vec_juridico.model", "embeddings_roberta_originales.npz", "vectorizador_bow.joblib",
              "vectorizador_tfidf.joblib"]:
        if not (CARPETA_SALIDA / f).exists():
            return False, f"falta {CARPETA_SALIDA / f}"
    return True, "ok"


def paso_e2(args):
    paso("1. E2 (datos y representaciones)")
    ok, motivo = e2_valido()
    if ok and not args.forzar_e2:
        print("[todo] E2 guardado correcto: se reutiliza.")
        return
    print(f"[todo] Se regenera el E2 ({'forzado' if args.forzar_e2 else motivo}). Necesita internet y varios minutos.")
    correr(["--etapa", "e2"], titulo="E2")
    ok, motivo = e2_valido()
    if not ok:
        sys.exit(f"[todo] El E2 regenerado no es valido: {motivo}")


def archivar(args):
    """Mueve los resultados anteriores a resultados_*_antiguo_<fecha>/ para no mezclar ejecuciones.
    La carpeta de la E4 solo se archiva si se van a ejecutar las dos etapas que escriben en ella."""
    paso("2. Archivando resultados anteriores")
    carpetas = [E3] if "e3" not in args.saltar else []
    if not {"e4", "resumen"} & set(args.saltar):
        carpetas.append(E4)
    for c in carpetas:
        if c.exists() and any(c.iterdir()):
            destino = Path(f"{c.name}_antiguo_{datetime.now():%Y%m%d_%H%M%S}")
            c.rename(destino)
            print(f"[todo] {c}/ anterior movido a {destino}/ (puedes borrarlo).")
    for h in (E3_HUMO, E4_HUMO):
        shutil.rmtree(h, ignore_errors=True)


def paso_humo(args, etapas):
    paso("3. Prueba de humo de cada etapa (pocos textos) -> carpetas temporales")
    env = {"E3_SALIDA": str(E3_HUMO), "E4_SALIDA": str(E4_HUMO)}
    for e in etapas:
        correr(opciones(args, e, True), env_extra=env, titulo=f"humo {e}")
    for h in (E3_HUMO, E4_HUMO):
        shutil.rmtree(h, ignore_errors=True)
    print("[todo] Prueba de humo OK (carpetas temporales borradas).")


# ---------------------------------------------------------------- verificacion
def leer(carpeta, nombre):
    ruta = carpeta / nombre
    return pd.read_csv(ruta, encoding="utf-8-sig") if ruta.exists() else None


def verificar_e3(args, usar_externo, n_test, anadir):
    if args.fase in ("1", "todo"):
        t = leer(E3, "tabla_fase1_tecnicismos.csv")
        anadir(t is not None, "E3 fase 1: existe tabla_fase1_tecnicismos.csv")
        if t is not None:
            anadir({"f1_std", "f1_ic95_s0", "n_semillas"} <= set(t.columns), "fase 1: columnas f1_std, IC95 y n_semillas")
            deep = t[t["familia"] == "deep"]
            anadir(len(deep) > 0 and (deep["n_semillas"] == args.semillas).all(),
                   f"fase 1: todas las redes entrenadas con {args.semillas} semillas")
            anadir(t["modelo"].str.contains("autoatención").any(), "fase 1: variantes con atencion")
            anadir(t["modelo"].str.contains("POS").any() and t["modelo"].str.contains("extendido").any(),
                   "fase 1: features no textuales (POS / rasgos extendidos)")
            if not args.sin_bert:
                anadir(t["modelo"].str.contains("BERTIN fine-tuneado").any(), "fase 1: BERTIN fine-tuneado")
            if usar_externo:
                anadir(t["modelo"].str.contains("externo").any(), "fase 1: variantes con dataset externo")
        for f in ["grid_shallow_tecnicismos.csv", "candidatos_glosario.csv", "analisis_fase1_dimensiones.csv",
                  "analisis_fase1_top_errores.csv", "muestra_validacion_etiquetas.csv"]:
            anadir((E3 / f).exists(), f"existe {f}")

    if args.fase in ("3", "todo"):
        t = leer(E3, "tabla_fase3_simplificacion.csv")
        anadir(t is not None, "E3 fase 3: existe tabla_fase3_simplificacion.csv")
        if t is not None:
            anadir({"bleu_test_ic", "n_semillas"} <= set(t.columns), "fase 3: columnas bleu_test_ic y n_semillas")
            if args.beam:
                anadir("bleu_test_beam" in t.columns and t["bleu_test_beam"].notna().any(), "fase 3: BLEU con beam search")
            anadir(t["modelo"].str.contains("copia").any(), "fase 3: variante con mecanismo de copia")
            anadir(t["modelo"].str.contains("sin atención").any(), "fase 3: ablacion sin atencion")
            if usar_externo:
                anadir(t["modelo"].str.contains("externo").any(), "fase 3: variantes con dataset externo")
            copia = t[t["modelo"] == "Baseline: copiar el original"]
            if len(copia):
                c = float(copia["bleu_test"].iloc[0])
                anadir(abs(c - 24.09) > 0.5, f"fase 3: baseline 'copiar' = {c:.2f} (24.09 era el valor CON el prefijo)")
        salidas = E3 / "salidas_test_completas.json"
        if salidas.exists():
            n = len(json.load(open(salidas, encoding="utf-8"))["originales"])
            anadir(n == n_test, f"salidas_test_completas.json tiene {n} textos de test (esperado {n_test}; 60 = humo)")
        else:
            anadir(False, "existe salidas_test_completas.json")
        for f in ["analisis_fase3_salidas.csv", "ejemplos_fase3.md"]:
            anadir((E3 / f).exists(), f"existe {f}")
        if not args.sin_hp:
            anadir((E3 / "grid_seq2seq.csv").exists(), "existe grid_seq2seq.csv (busqueda de hiperparametros)")

    rap = [p.name for p in E3.glob("*_rapido*")] if E3.exists() else []
    anadir(not rap, "resultados_e3/ no contiene ficheros de la prueba de humo" + (f" ({rap})" if rap else ""))
    d = leer(E3, "muestra_validacion_etiquetas.csv")
    if d is not None and "etiqueta_manual" in d:
        hechas = int(pd.to_numeric(d["etiqueta_manual"], errors="coerce").notna().sum())
        print(f"  [INFO] validacion manual de etiquetas: {hechas}/{len(d)} tokens etiquetados")


def verificar_e4(args, n_test, anadir):
    esperado = n_test if args.n_test == 0 else min(args.n_test, n_test)
    t = leer(E4, "tabla_fase3_transformer.csv")
    anadir(t is not None, "E4 Llama: existe tabla_fase3_transformer.csv")
    if t is not None:
        for modo in args.modos:
            anadir(t["modelo"].str.contains(f"({modo})", regex=False).any(), f"E4 Llama: fila del modo {modo}")
        anadir((t["n_test"] == esperado).all(), f"E4 Llama: evaluado sobre {esperado} textos de test "
                                                f"(los {n_test} del test si n_test=0)")
        anadir(t["bleu_test"].notna().all(), "E4 Llama: BLEU de test calculado en todas las filas")
    corto = args.modelo_hf.split("/")[-1]
    for modo in args.modos:
        anadir((E4 / f"preds_{corto}_{modo}_test.csv").exists(), f"existe preds_{corto}_{modo}_test.csv")


def verificar_resumen(args, n_test, anadir):
    esperado = n_test if args.n_resumen == 0 else min(args.n_resumen, n_test)
    t = leer(E4, "tabla_resumen_mt5.csv")
    anadir(t is not None and len(t) == 2, "Resumen: existe tabla_resumen_mt5.csv (mT5 + linea base)")
    if t is not None:
        anadir((t["n_textos"] == esperado).all(), f"Resumen: {esperado} textos resumidos")
    for f in ["tabla_analisis_modelos.csv", "resumenes_mt5.csv", "evaluacion_humana_resumenes.csv"]:
        anadir((E4 / f).exists(), f"existe {f}")
    h = leer(E4, "evaluacion_humana_resumenes.csv")
    if h is not None:
        hechas = int(pd.to_numeric(h["fidelidad_1_5"], errors="coerce").notna().sum())
        print(f"  [INFO] evaluacion humana de resumenes: {hechas}/{len(h)} puntuados"
              f"{' (pendiente: rellenar el CSV a mano)' if hechas == 0 else ''}")


def n_test_corpus():
    ruta = CARPETA_SALIDA / "corpus_procesado.csv"
    return int((pd.read_csv(ruta, usecols=["split"])["split"] == "test").sum())


def verificar(args, usar_externo):
    paso("5. Verificando resultados")
    chk = []

    def anadir(ok, msg):
        chk.append((ok, msg))
        print(("  [OK]  " if ok else "  [FALLO] ") + msg)

    n_test = n_test_corpus()
    if "e3" not in args.saltar:
        verificar_e3(args, usar_externo, n_test, anadir)
    if "e4" not in args.saltar:
        verificar_e4(args, n_test, anadir)
    if "resumen" not in args.saltar:
        verificar_resumen(args, n_test, anadir)

    fallos = [m for ok, m in chk if not ok]
    if fallos:
        print(f"\n[todo] {len(fallos)} comprobacion(es) FALLARON. Corrigelas antes de entregar:")
        for m in fallos:
            print("   -", m)
    else:
        print("\n[todo] Todas las comprobaciones han pasado.")
    return not fallos


# ---------------------------------------------------------------- tablas para la memoria
def _md(df, columnas=None):
    """DataFrame -> tabla markdown. Columnas de recuento (n_*, epocas, hidden...) como enteros; el resto con
    3 decimales si son menores que 2 (F1, precision...) y con 2 en los demas casos (BLEU, porcentajes...)."""
    cols = [c for c in (columnas or list(df.columns)) if c in df.columns]
    contadores = {c for c in cols if c.startswith("n_") or c in ("epocas", "hidden", "ventana")}

    def f(v, c):
        if isinstance(v, str):
            return v.replace("|", "/").replace("\n", " ")
        if pd.isna(v):
            return "-"
        v = float(v)
        if c in contadores and v.is_integer():
            return str(int(v))
        return f"{v:.3f}" if abs(v) < 2 else f"{v:.2f}"

    filas = ["| " + " | ".join(f(v, c) for v, c in zip(r, cols)) + " |" for r in df[cols].values]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols), *filas])


def _seccion(carpeta, csv, titulo, columnas=None, ordenar=None):
    d = leer(carpeta, csv)
    if d is None:
        return []
    if ordenar and ordenar in d.columns:
        d = d.sort_values(ordenar)
    return [f"## {titulo}\n", _md(d, columnas), ""]


def generar_tablas(args, n_test):
    paso("6. Generando tablas para la memoria")
    ahora = f"{datetime.now():%Y-%m-%d %H:%M}"

    # --- E3
    if E3.exists():
        p = [f"# Tablas del E3 (generadas el {ahora})\n"]
        p += _seccion(E3, "tabla_fase1_tecnicismos.csv", "Fase 1 · palabras complejas (test; deep = media de semillas)",
                      ["modelo", "accuracy", "precision", "recall", "f1", "f1_std", "f1_ic95_s0", "f1_val", "hiperparametros"])
        g = leer(E3, "grid_shallow_tecnicismos.csv")
        if g is not None:
            cols = [c for c in ["modelo", "rasgos"] if c in g.columns]
            p += ["## Fase 1 · mejor combinacion de la rejilla shallow (F1 en validacion)\n",
                  _md(g.loc[g.groupby(cols)["f1_val"].idxmax()],
                      ["modelo", "rasgos", "ventana", "C", "class_weight", "f1_val"]), ""]
        p += _seccion(E3, "tabla_fase3_simplificacion.csv", "Fase 3 · simplificacion (BLEU, 0-100)",
                      ["modelo", "bleu_val", "bleu_test", "bleu_test_std", "bleu_test_beam", "bleu_test_ic",
                       "cobertura_emb", "epocas", "n_semillas", "hiperparametros"])
        p += _seccion(E3, "analisis_fase3_salidas.csv", "Fase 3 · propiedades de las salidas (test)",
                      ["sistema", "palabras_media", "ratio_longitud_vs_ref", "trigramas_repetidos_pct",
                       "cifras_conservadas_pct", "entidades_conservadas_pct"])
        p += _seccion(E3, "grid_seq2seq.csv", "Fase 3 · busqueda de hiperparametros del seq2seq (loss de validacion)",
                      ["hidden", "dropout", "lr", "loss_val", "epocas"], ordenar="loss_val")
        (E3 / "tablas_para_informe.md").write_text("\n".join(p), encoding="utf-8")
        print(f"[todo] Escrito {E3 / 'tablas_para_informe.md'}")

    # --- E4
    if E4.exists():
        p = [f"# Tablas de la E4 (generadas el {ahora})\n"]
        p += _seccion(E4, "tabla_fase3_transformer.csv", "Simplificacion con Llama 3.1 (test)")
        p += _seccion(E4, "tabla_resumen_mt5.csv", "Resumen con mT5 frente a la linea base de primera frase (test)")
        p += _seccion(E4, "tabla_analisis_modelos.csv", "Analisis de modelos candidatos para otra tarea",
                      ["modelo", "tarea", "encaja", "decision"])
        (E4 / "tablas_para_informe.md").write_text("\n".join(p), encoding="utf-8")
        print(f"[todo] Escrito {E4 / 'tablas_para_informe.md'}")

    # --- Comparacion E3 vs E4 en simplificacion (lo que pide el enunciado: comparar con la primera iteracion)
    a, b = leer(E3, "tabla_fase3_simplificacion.csv"), leer(E4, "tabla_fase3_transformer.csv")
    if a is not None and b is not None:
        a = a.assign(etapa="E3", n_test=n_test)
        b = b.assign(etapa="E4", bleu_test_beam=float("nan"))
        c = pd.concat([a[["etapa", "modelo", "bleu_test", "bleu_test_beam", "n_test"]],
                       b[["etapa", "modelo", "bleu_test", "bleu_test_beam", "n_test"]]]).sort_values(
            "bleu_test", ascending=False)
        aviso = ("\n\nOjo: si n_test de la E4 es menor que el de la E3, la comparacion no es sobre los mismos textos. "
                 "Comprobad tambien que el BLEU de la E4 se calcula igual que el de la E3 (mayusculas, tokenizacion).")
        (E4 / "comparacion_e3_e4.md").write_text(
            f"# Simplificacion: E3 (GRU) frente a E4 (Transformer), BLEU de test\n\n{_md(c)}{aviso}\n", encoding="utf-8")
        print(f"[todo] Escrito {E4 / 'comparacion_e3_e4.md'}")

    try:
        import torch
        torch_v, gpu = torch.__version__, torch.cuda.is_available()
    except Exception:
        torch_v, gpu = None, None
    E3.mkdir(exist_ok=True)
    meta = {"fecha": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "torch": torch_v, "gpu": gpu, "ajustes": vars(args), "semillas": SEMILLAS[:args.semillas],
            "tiempos_s": TIEMPOS}
    (E3 / "ejecucion.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")


def todo(args):
    t0 = time.time()
    etapas = etapas_activas(args)
    usar_externo = "e3" in etapas and (not args.sin_externo) and externo_conectado()
    if args.etapa != "verificar":
        comprobar_entorno(args, etapas)
        paso_e2(args)
        if not args.no_archivar:
            archivar(args)
        if "humo" not in args.saltar:
            paso_humo(args, etapas)
        for e in etapas:
            paso(f"4. Etapa {e} (puede tardar horas)")
            correr(opciones(args, e, False), titulo=e)
        print(f"\n[todo] Ejecucion terminada en {(time.time() - t0) / 60:.1f} min")
    ok = verificar(args, usar_externo)
    generar_tablas(args, n_test_corpus())
    print("\n[todo] Resultados en resultados_e2/, resultados_e3/ y resultados_e4/. Siguiente paso: pegar los "
          "tablas_para_informe.md y comparacion_e3_e4.md en la memoria.")
    if not ok:
        sys.exit(1)


# ======================================================================================================
def main():
    ap = argparse.ArgumentParser(description="Pipeline NLP completo: E2 + E3 + E4 con comprobaciones")
    ap.add_argument("--etapa", choices=["todo", "e2", "e3", "e4", "resumen", "verificar"], default="todo",
                    help="todo (por defecto) o una sola etapa; 'verificar' no entrena: comprueba y genera tablas")
    ap.add_argument("--saltar", nargs="*", default=[], choices=["humo", "e3", "e4", "resumen"],
                    help="partes del 'todo' que no se ejecutan (p. ej. --saltar humo e4)")
    ap.add_argument("--rapido", action="store_true", help="prueba de humo: pocos textos (se usa dentro de 'todo')")
    ap.add_argument("--forzar-e2", action="store_true", help="regenerar el E2 aunque sea valido")
    ap.add_argument("--no-archivar", action="store_true", help="no mover resultados anteriores")
    # E3
    ap.add_argument("--fase", choices=["1", "3", "todo"], default="todo", help="E3: fase a ejecutar")
    ap.add_argument("--sin-deep", action="store_true", help="E3: sin redes neuronales")
    ap.add_argument("--sin-bert", action="store_true", help="E3: sin RoBERTa/BERTIN (si no hay GPU)")
    ap.add_argument("--sin-hp", action="store_true", help="E3: sin busqueda de hiperparametros del seq2seq")
    ap.add_argument("--sin-externo", action="store_true", help="E3: sin las variantes con dataset externo")
    ap.add_argument("--variantes", nargs="*", help="E3: nombres exactos de las variantes de redes a ejecutar")
    ap.add_argument("--semillas", type=int, default=len(SEMILLAS), help=f"E3: semillas por red (1-{len(SEMILLAS)})")
    ap.add_argument("--beam", type=int, default=BEAM, help="E3: tamano del haz (0 = solo voraz)")
    # E4: Llama
    ap.add_argument("--modos", nargs="+", choices=["zero", "few", "lora"], default=["zero", "few"],
                    help="E4: modos de Llama (lora = fine-tuning QLoRA, lento)")
    ap.add_argument("--modelo-hf", default="meta-llama/Llama-3.1-8B-Instruct",
                    help="E4: modelo de HuggingFace (p. ej. meta-llama/Llama-3.2-3B-Instruct si falta memoria o tiempo)")
    ap.add_argument("--n-val", type=int, default=100, help="E4: textos de validacion a evaluar (0 = todos)")
    ap.add_argument("--n-test", type=int, default=0, help="E4: textos de test a evaluar (0 = todos)")
    ap.add_argument("--n-train", type=int, default=0, help="E4: textos de train para few-shot/LoRA (0 = todos)")
    ap.add_argument("--epocas-lora", type=int, default=1, help="E4: epocas del QLoRA")
    ap.add_argument("--batch-gen", type=int, default=8, help="E4: lote al generar (bajarlo si falta memoria)")
    ap.add_argument("--sin-cuant", action="store_true", help="E4: fp16 en vez de 4 bits (necesita >16 GB)")
    # Resumen: mT5
    ap.add_argument("--modelo-resumen", default="csebuetnlp/mT5_multilingual_XLSum", help="Resumen: modelo de HuggingFace")
    ap.add_argument("--n-resumen", type=int, default=0, help="Resumen: textos de test a resumir (0 = todos)")
    args = ap.parse_args()
    args.semillas = max(1, min(args.semillas, len(SEMILLAS)))

    if args.etapa in ("e2", "e3", "e4", "resumen"):
        ejecutar_etapa(args)
    else:
        todo(args)


if __name__ == "__main__":
    main()