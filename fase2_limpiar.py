"""Fase 2, paso 1: filtra candidatos_glosario.csv y deja una lista corta para revisar a mano."""
import pandas as pd

c = pd.read_csv("resultados_e3/candidatos_glosario.csv")
# 1. Quitar lemas con dos palabras (error de spaCy, p. ej. "ofrecer él")
c = c[~c["lema"].str.contains(" ")]
# 2. Quedarse solo con sustantivos y adjetivos (los verbos y adverbios corrientes no son términos jurídicos)
c = c[c["pos_mas_frecuente"].isin(["NOUN", "ADJ"])]
# 3. Quitar palabras muy generales que no son jurídicas
generales = {"través", "parte", "tipo", "forma", "caso", "modo", "nivel", "medio", "lado", "manera",
             "usuario", "portal", "navegación", "dato", "equipo", "zona", "momento", "número",
             "papel", "lugar", "línea", "cuenta", "primero", "siguiente", "principal", "mejor",
             "mayor", "último", "propio", "particular", "gran", "anterior", "posible", "diferente"}
c = c[~c["lema"].isin(generales)]
# 4. Dejar las más marcadas como complejas y ordenar por frecuencia
c = c[c["proporcion_marcado"] >= 0.8].sort_values("apariciones_totales", ascending=False).head(60)
c["es_juridico"] = ""   # <- rellenad a mano con si / no
c.to_csv("resultados_e3/candidatos_limpios.csv", index=False)
print(c[["lema", "pos_mas_frecuente", "apariciones_totales"]].to_string(index=False))


import pandas as pd
c = pd.read_csv("resultados_e3/candidatos_limpios.csv")
si = {"competencia","prestación","órgano","organismo","entidad","institución","responsable","tercero",
      "obligado","artículo","interés","tratamiento","objeto","efecto","medida","reforma","sociedad"}
quiza = {"ciudadano","función","actuación","coordinación","control","materia","ámbito","gestión",
         "aplicación","base","inversión","carácter","situación","territorio"}
c["es_juridico"] = c["lema"].map(lambda x: "si" if x in si else ("quiza" if x in quiza else "no"))
c.to_csv("resultados_e3/candidatos_limpios.csv", index=False)
print(c["es_juridico"].value_counts())