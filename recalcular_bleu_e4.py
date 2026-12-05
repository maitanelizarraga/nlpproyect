"""Recalcula el BLEU de la E4 con el MISMO calculo que la E3 (metricas.bleu), a partir de los
preds_*.csv ya generados. No ejecuta ningun modelo. Actualiza tabla_fase3_transformer.csv
(guarda una copia con el BLEU antiguo) y escribe la comparacion E3 vs E4."""
import shutil
from pathlib import Path
import pandas as pd
from metricas import bleu, bleu_ic          # el BLEU normalizado de la E3

E3, E4 = Path("resultados_e3"), Path("resultados_e4")
tabla = E4 / "tabla_fase3_transformer.csv"
t = pd.read_csv(tabla)
shutil.copy(tabla, E4 / "tabla_fase3_transformer_bleu_antiguo.csv")     # copia de seguridad

for i, fila in t.iterrows():
    corto, modo = fila["modelo"].split(" (")[0], fila["modelo"].split("(")[1].rstrip(")")
    for parte in ("val", "test"):
        d = pd.read_csv(E4 / f"preds_{corto}_{modo}_{parte}.csv")
        hip = d["prediccion"].fillna("").astype(str).tolist()
        ref = d["referencia"].astype(str).tolist()
        t.loc[i, f"bleu_{parte}"] = bleu(hip, ref)
        if parte == "test":
            t.loc[i, "bleu_test_ic"] = bleu_ic(hip, ref)      # intervalo de confianza al 95 %
t.to_csv(tabla, index=False)
print(t[["modelo", "bleu_val", "bleu_test", "bleu_test_ic", "cifras_pct", "entidades_pct"]].round(2).to_string(index=False))

# Comparacion con la E3 (mismos 615 textos de test)
e3 = pd.read_csv(E3 / "tabla_fase3_simplificacion.csv")
e3["etapa"], t["etapa"] = "E3 (GRU)", "E4 (Llama)"
cols = ["etapa", "modelo", "bleu_test"]
comp = pd.concat([e3[cols], t[cols]]).sort_values("bleu_test", ascending=False)
comp.to_csv(E4 / "comparacion_e3_e4.csv", index=False)
print("\n=== E3 frente a E4 (BLEU de test, mismo calculo) ===")
print(comp.round(2).to_string(index=False))