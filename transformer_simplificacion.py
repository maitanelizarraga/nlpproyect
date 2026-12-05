"""
E4 - Fase 3 (simplificacion) con un Transformer: Llama 3.1 8B Instruct (Meta).

Llama es un modelo de lenguaje "decoder-only": no tiene encoder y decoder separados,
sino que recibe un prompt y continua escribiendo. Por eso la tarea de simplificacion se plantea asi:
    prompt = instruccion + texto juridico original   ->   el modelo escribe el texto en lenguaje claro

Se evaluan tres modos, de menos a mas esfuerzo, sobre los MISMOS train/val/test de la E2/E3:
    zero : solo la instruccion, sin ejemplos (el modelo no ve ningun dato nuestro).
    few  : la instruccion + 3 ejemplos reales del TRAIN, elegidos por similitud con el texto de entrada.
    lora : fine-tuning ligero (QLoRA) con el train completo; es el equivalente justo del GRU de la E3,
           que tambien se entreno con el train.

Metricas: BLEU (sacrebleu, igual que en la E3), conservacion de cifras y de entidades, y longitud.
"""
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sacrebleu
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          Trainer, TrainingArguments, set_seed)
from metricas import bleu as bleu_e3   # el MISMO BLEU que en la E3 (normaliza antes de calcular)

# Carpeta de resultados de la E4. El orquestador (main.py) la cambia con E4_SALIDA en la prueba de humo.
SALIDA_E4 = Path(os.environ.get("E4_SALIDA", "resultados_e4"))

# Modelo "gated": hay que aceptar la licencia en su pagina de HuggingFace e iniciar sesion con un token
# (huggingface-cli login, o notebook_login() en Colab). Alternativa mas ligera: meta-llama/Llama-3.2-3B-Instruct
MODELO_HF = "meta-llama/Llama-3.1-8B-Instruct"

# Instruccion que recibe el modelo. Insiste en no tocar los datos, porque en un texto juridico
# inventar o perder una cifra es un error grave (lo vimos en la E3 con las metricas de cifras/entidades).
PROMPT_SISTEMA = (
    "Eres un experto en lenguaje claro. Tu tarea es reescribir textos juridicos y administrativos "
    "en espanol para que cualquier ciudadano los entienda. Reglas: usa frases cortas y palabras sencillas; "
    "conserva exactamente las cifras, importes, fechas, nombres propios e instituciones; no anadas "
    "informacion que no este en el texto; no expliques nada. Responde solo con el texto reescrito."
)


# --------------------------------------------------------------------------------------------------
# 1. Carga del modelo
# --------------------------------------------------------------------------------------------------
def cargar_modelo(nombre=MODELO_HF, cuantizar=True):
    """Carga tokenizador y modelo.
    Un modelo de 8B en fp16 ocupa unos 16 GB: no cabe en una T4 de Colab (16 GB) con margen para generar.
    Con cuantizar=True se carga en 4 bits (NF4, ~5 GB), con una perdida de calidad pequena."""
    tok = AutoTokenizer.from_pretrained(nombre)
    tok.padding_side = "left"          # para generar en lotes hay que rellenar por la izquierda
    if tok.pad_token is None:
        # Llama no trae token de relleno: se usa el reservado para ello si existe, y si no, el de fin de texto
        pad = "<|finetune_right_pad_id|>"
        tok.pad_token = pad if pad in tok.get_vocab() else tok.eos_token

    kw = {"device_map": "auto"}
    if cuantizar:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    else:
        kw["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(nombre, **kw)
    model.eval()
    return tok, model


# --------------------------------------------------------------------------------------------------
# 2. Construccion de los prompts
# --------------------------------------------------------------------------------------------------
def _turno_usuario(texto):
    return {"role": "user", "content": f"Texto original:\n{texto}\n\nTexto en lenguaje claro:"}


def mensajes_zero(texto):
    """Zero-shot: instruccion + texto. Es tambien el formato que se usa para el fine-tuning."""
    return [{"role": "system", "content": PROMPT_SISTEMA}, _turno_usuario(texto)]


class SelectorEjemplos:
    """Para el few-shot: dado un texto, devuelve los k textos de TRAIN mas parecidos (TF-IDF + coseno).
    Los ejemplos salen siempre de train, nunca de val ni test, para no hacer trampa."""

    def __init__(self, train, k=3):
        self.train = train.reset_index(drop=True)
        self.k = k
        self.vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)
        self.X = self.vec.fit_transform(self.train["question"].astype(str))

    def vecinos(self, texto):
        sims = linear_kernel(self.vec.transform([texto]), self.X).ravel()
        idx = sims.argsort()[::-1][:self.k]
        return idx[::-1]               # el mas parecido va el ultimo, justo antes de la pregunta real


def mensajes_few(texto, selector):
    """Few-shot: la instruccion + k pares (original -> simplificado) reales + el texto a simplificar."""
    msgs = [{"role": "system", "content": PROMPT_SISTEMA}]
    for i in selector.vecinos(texto):
        fila = selector.train.iloc[i]
        msgs.append(_turno_usuario(str(fila["question"])))
        msgs.append({"role": "assistant", "content": str(fila["answer"])})
    msgs.append(_turno_usuario(texto))
    return msgs


# --------------------------------------------------------------------------------------------------
# 3. Generacion en lotes
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def generar(model, tok, lista_mensajes, batch_size=8, max_new_tokens=256):
    """Genera una simplificacion por cada conversacion. Decodificacion voraz (do_sample=False), asi que
    es determinista: el mismo prompt da siempre la misma salida (no hay desviacion entre semillas).
    Se ordenan los prompts por longitud para que cada lote tenga poco relleno y vaya mas rapido."""
    textos = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in lista_mensajes]
    orden = sorted(range(len(textos)), key=lambda i: len(textos[i]))
    salidas = [None] * len(textos)
    for ini in tqdm(range(0, len(orden), batch_size), desc="generando"):
        ids = orden[ini:ini + batch_size]
        # add_special_tokens=False: la plantilla de chat ya incluye los tokens especiales
        enc = tok([textos[i] for i in ids], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        nuevos = out[:, enc["input_ids"].shape[1]:]          # solo lo generado, sin el prompt
        for i, t in zip(ids, tok.batch_decode(nuevos, skip_special_tokens=True)):
            salidas[i] = t.strip()
    return salidas


# --------------------------------------------------------------------------------------------------
# 4. Metricas
# --------------------------------------------------------------------------------------------------
def _numeros(texto):
    """Cifras de un texto: 22,7 / 750 / 2024 / 1.500..."""
    return set(re.findall(r"\d+(?:[.,]\d+)*", texto))


def evaluar(preds, refs, fuentes, nlp):
    """BLEU frente a la referencia (GPT-3.5), % de cifras y de entidades del ORIGINAL que se conservan,
    y longitud media en palabras. Son las mismas ideas que las metricas de la E3 (Cuadro 6.2)."""
    bleu = bleu_e3(preds, refs)

    n_cif = ok_cif = n_ent = ok_ent = 0
    for src, pred, doc in zip(fuentes, preds, nlp.pipe(fuentes, batch_size=32)):
        cifras = _numeros(src)
        n_cif += len(cifras)
        ok_cif += len(cifras & _numeros(pred))
        pl = pred.lower()
        ents = {e.text.lower() for e in doc.ents}
        n_ent += len(ents)
        ok_ent += sum(1 for e in ents if e in pl)
    return {
        "bleu": bleu,
        "cifras_pct": 100 * ok_cif / n_cif if n_cif else float("nan"),
        "entidades_pct": 100 * ok_ent / n_ent if n_ent else float("nan"),
        "palabras_media": float(np.mean([len(p.split()) for p in preds])),
    }


# --------------------------------------------------------------------------------------------------
# 5. Fine-tuning ligero (QLoRA)
# --------------------------------------------------------------------------------------------------
def entrenar_lora(model, tok, train, epocas=1, semilla=123, cuantizado=True, max_len=768):
    """Ajusta Llama con LoRA: no se tocan los 8B de pesos, solo se entrenan unas matrices pequenas
    (adaptadores) anadidas a las capas de atencion. Asi cabe en una GPU de 16 GB.
    El modelo aprende pares (prompt -> simplificacion); la perdida se calcula SOLO sobre la respuesta."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if cuantizado:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    # Tokenizacion: etiquetas = -100 en el prompt (se ignora) y los ids reales en la respuesta
    datos = []
    for q, a in zip(train["question"].astype(str), train["answer"].astype(str)):
        msgs = mensajes_zero(q)
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        completo = tok.apply_chat_template(msgs + [{"role": "assistant", "content": a.strip()}], tokenize=False)
        if not completo.startswith(prompt):                    # por seguridad con la plantilla
            completo = prompt + a.strip() + tok.eos_token
        ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
        ids_c = tok(completo, add_special_tokens=False)["input_ids"][:max_len]
        labels = ([-100] * len(ids_p) + ids_c[len(ids_p):])[:max_len]
        datos.append({"input_ids": ids_c, "labels": labels})

    def collate(lote):
        """Rellena cada lote hasta la longitud del ejemplo mas largo."""
        m = max(len(b["input_ids"]) for b in lote)
        pad = tok.pad_token_id
        ids = [b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in lote]
        att = [[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in lote]
        lab = [b["labels"] + [-100] * (m - len(b["labels"])) for b in lote]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att), "labels": torch.tensor(lab)}

    args = TrainingArguments(
        output_dir=str(SALIDA_E4 / "lora_tmp"),
        per_device_train_batch_size=2, gradient_accumulation_steps=8,   # lote efectivo de 16
        num_train_epochs=epocas, learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
        fp16=True, gradient_checkpointing=True, optim="paged_adamw_8bit" if cuantizado else "adamw_torch",
        logging_steps=20, save_strategy="no", report_to="none", seed=semilla, remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=datos, data_collator=collate).train()

    # Volver a modo generacion (con gradient checkpointing activo no se puede usar la cache y va muy lento)
    try:
        model.gradient_checkpointing_disable()
    except Exception:
        pass
    model.config.use_cache = True
    model.eval()
    model.save_pretrained(str(SALIDA_E4 / "lora_llama"))
    return model


# --------------------------------------------------------------------------------------------------
# 6. Funcion principal de la Fase 3 con Transformer
# --------------------------------------------------------------------------------------------------
def ejecutar_fase3_transformer(train, val, test, nlp, modos=("zero", "few"), n_val=100, n_test=0,
                               n_train=0, epocas_lora=1, batch_gen=8, cuantizar=True, semilla=123,
                               modelo_hf=MODELO_HF):
    """Ejecuta los modos pedidos y devuelve una lista de diccionarios (una fila de tabla por modo).
    n_val / n_test / n_train = 0 significa 'usar todo'. Con un LLM de 8B generar 615 textos es lento, asi que
    se puede evaluar sobre los primeros N (siempre los mismos, por lo que la comparacion es reproducible)."""
    SALIDA_E4.mkdir(parents=True, exist_ok=True)
    set_seed(semilla)
    val_s = val.head(n_val) if n_val else val
    test_s = test.head(n_test) if n_test else test
    train_s = train.head(n_train) if n_train else train
    print(f"[E4] val={len(val_s)} test={len(test_s)} train(para few/lora)={len(train_s)} | modos={list(modos)}")

    tok, model = cargar_modelo(nombre=modelo_hf, cuantizar=cuantizar)
    corto = modelo_hf.split("/")[-1]                      # p. ej. Llama-3.1-8B-Instruct
    selector = SelectorEjemplos(train_s, k=3) if "few" in modos else None
    filas = []

    def correr(modo, constructor):
        """Genera en val y test, evalua, guarda las predicciones en CSV y anade la fila de resultados."""
        res = {}
        for nombre, df in (("val", val_s), ("test", test_s)):
            fuentes = df["question"].astype(str).tolist()
            refs = df["answer"].astype(str).tolist()
            preds = generar(model, tok, [constructor(t) for t in fuentes], batch_size=batch_gen)
            res[nombre] = evaluar(preds, refs, fuentes, nlp)
            pd.DataFrame({"document_id": df["document_id"].values, "original": fuentes,
                          "referencia": refs, "prediccion": preds}
                         ).to_csv(SALIDA_E4 / f"preds_{corto}_{modo}_{nombre}.csv", index=False)
        filas.append({
            "modelo": f"{corto} ({modo})", "familia": "Transformer (decoder-only)",
            "representacion": {"zero": "prompt", "few": "prompt + 3 ejemplos", "lora": "QLoRA"}[modo],
            "bleu_val": res["val"]["bleu"], "bleu_test": res["test"]["bleu"],
            "cifras_pct": res["test"]["cifras_pct"], "entidades_pct": res["test"]["entidades_pct"],
            "palabras_media": res["test"]["palabras_media"], "n_val": len(val_s), "n_test": len(test_s)})
        print(f"[E4] {modo}: BLEU val {res['val']['bleu']:.2f} | test {res['test']['bleu']:.2f} | "
              f"cifras {res['test']['cifras_pct']:.1f}% | entidades {res['test']['entidades_pct']:.1f}%")

    if "zero" in modos:
        correr("zero", mensajes_zero)
    if "few" in modos:
        correr("few", lambda t: mensajes_few(t, selector))
    if "lora" in modos:                  # el ultimo, porque LoRA modifica el modelo en memoria
        model = entrenar_lora(model, tok, train_s, epocas=epocas_lora, semilla=semilla, cuantizado=cuantizar)
        correr("lora", mensajes_zero)
    return filas