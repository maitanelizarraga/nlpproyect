"""E4 - Fase 2: Llama-3.1-8B-Instruct zero-shot SIN y CON definiciones del DPEJ en el prompt.

Archivos que hay que subir a Colab (panel de la izquierda, carpeta /content):
  1. glosario_dpej.csv                                  (resultados_e3/)
  2. preds_Llama-3.1-8B-Instruct_zero_test.csv          (resultados_e4/; solo se usan las columnas
                                                         document_id, original y referencia)
Necesita GPU (Entorno de ejecucion > T4) y un token de Hugging Face con acceso a meta-llama/Llama-3.1-8B-Instruct.

Pasos: (1) cobertura del glosario en test, (2) eleccion de textos, (3) generar sin y con definiciones,
(4) cifras conservadas, BLEU y CSV para leer a mano.
Cada bloque "# %%" es una celda de Colab.
"""
# %% Celda 1 - instalar (solo en Colab)
# !pip -q install transformers accelerate bitsandbytes sacrebleu

# %% Celda 2 - ajustes
import re, random
import numpy as np
import pandas as pd

RUTA_GLOSARIO = "glosario_dpej.csv"
RUTA_TEST = "preds_Llama-3.1-8B-Instruct_zero_test.csv"
N_TEXTOS = 30            # cuantos textos del test se usan
MAX_DEF = 3              # maximo de definiciones por texto (para no alargar el prompt)
SEMILLA = 0
MODELO = "meta-llama/Llama-3.1-8B-Instruct"

# %% Celda 3 - cargar glosario y test
glos = pd.read_csv(RUTA_GLOSARIO).fillna("")
usables = glos[(glos.tipo_coincidencia == "exacta") & (glos.encaja_con_uso == "si")].copy()
print(f"Terminos usables (entrada propia y encaja): {len(usables)}")
test = pd.read_csv(RUTA_TEST)[["document_id", "original", "referencia"]].astype(str)
print(f"Textos de test: {len(test)}")

def patron(t):
    """Palabra suelta, con plural y, si acaba en -o, tambien femenino (ciudadano, ciudadanas...)."""
    raiz = t[:-1] if t.endswith("o") else t
    fin = "[oa]" if t.endswith("o") else ""
    return re.compile(rf"\b{re.escape(raiz)}{fin}?(?:s|es)?\b", re.I)

PAT = {t: patron(t) for t in usables.termino}
DEF = dict(zip(usables.termino, usables.definicion))

def terminos_en(texto):
    return [t for t, p in PAT.items() if p.search(texto)]

# %% Celda 4 - cobertura (no necesita GPU)
test["terminos"] = test.original.map(terminos_en)
test["n_term"] = test.terminos.map(len)
print(f"Textos con >=1 termino del glosario: {(test.n_term > 0).sum()} de {len(test)} "
      f"({100 * (test.n_term > 0).mean():.1f} %)")
cob = pd.Series([t for l in test.terminos for t in l]).value_counts()
print(cob.to_string())
cob.rename("textos_o_apariciones").to_csv("cobertura_glosario.csv")

# %% Celda 5 - elegir textos (los que tienen mas terminos; desempate al azar con semilla fija)
random.seed(SEMILLA)
con = test[test.n_term > 0].copy()
con["azar"] = [random.random() for _ in range(len(con))]
sel = con.sort_values(["n_term", "azar"], ascending=[False, True]).head(N_TEXTOS).reset_index(drop=True)
print(f"Textos elegidos: {len(sel)} | terminos por texto (media): {sel.n_term.mean():.1f}")

# %% Celda 6 - cargar Llama en 4 bits
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
# from huggingface_hub import login; login()   # pegar el token de HF
tok = AutoTokenizer.from_pretrained(MODELO)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
modelo = AutoModelForCausalLM.from_pretrained(MODELO, quantization_config=bnb, device_map="auto")
modelo.eval()

# %% Celda 7 - prompts: son IGUALES salvo el bloque de definiciones
SISTEMA = "Eres un experto en lenguaje claro. Reescribes textos juridico-administrativos en espanol para que los entienda cualquier ciudadano."
def prompt(texto, definiciones=None):
    base = ("Simplifica el siguiente texto en espanol: usa frases cortas y palabras sencillas, "
            "conserva todas las cifras, fechas y nombres y no anadas informacion. "
            "Responde solo con el texto simplificado.\n")
    if definiciones:
        base += "\nDefiniciones juridicas de apoyo (Diccionario panhispanico del espanol juridico):\n"
        base += "\n".join(f"- {t}: {d}" for t, d in definiciones.items()) + "\n"
    base += f"\nTEXTO:\n{texto}"
    msgs = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": base}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def generar(p):
    x = tok(p, return_tensors="pt", add_special_tokens=False).to(modelo.device)
    y = modelo.generate(**x, max_new_tokens=768, do_sample=False, pad_token_id=tok.eos_token_id)  # voraz, como en E4
    return tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True).strip()

# %% Celda 8 - generar (unos 15-25 min con T4 para 30 textos x 2)
sin, con_def = [], []
for i, r in sel.iterrows():
    defs = {t: DEF[t] for t in r.terminos[:MAX_DEF]}
    sin.append(generar(prompt(r.original)))
    con_def.append(generar(prompt(r.original, defs)))
    print(i + 1, "/", len(sel), end="\r")
sel["sin_def"], sel["con_def"] = sin, con_def
sel["definiciones_dadas"] = sel.terminos.map(lambda l: "; ".join(l[:MAX_DEF]))
sel.drop(columns=["azar"]).to_csv("fase2_comparacion.csv", index=False)

# %% Celda 9 - metricas (mismo calculo que en E3/E4)
import sacrebleu
NUM = re.compile(r"\d+(?:[.,]\d+)*")
def cifras(preds, fuentes):
    v = []
    for h, s in zip(preds, fuentes):
        c = set(NUM.findall(s))
        if c: v.append(np.mean([x in h.lower() for x in c]))
    return 100 * float(np.mean(v))
def norm(t): return " ".join(re.findall(r"\w+|[^\w\s]", str(t).lower()))
def bleu(preds, refs):
    return sacrebleu.corpus_bleu([norm(h) for h in preds], [[norm(r) for r in refs]], tokenize="none").score
for nombre in ("sin_def", "con_def"):
    print(f"{nombre}: BLEU {bleu(sel[nombre], sel.referencia):.2f} | cifras {cifras(sel[nombre], sel.original):.1f} % "
          f"| palabras medias {sel[nombre].str.split().map(len).mean():.0f}")
print("Original: palabras medias", round(sel.original.str.split().map(len).mean()))
# Con solo 30 textos las diferencias pequenas NO son concluyentes: hay que leer los casos a mano
# (fase2_comparacion.csv: original, sin_def, con_def y definiciones_dadas) y contar en cuantos mejora, empata o empeora.