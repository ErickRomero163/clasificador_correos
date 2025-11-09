import pandas as pd
import matplotlib.pyplot as plt
import re
from collections import Counter

RUTA = "./spam.csv"

df = pd.read_csv(RUTA, encoding="latin-1")[["v1", "v2"]].rename(
    columns={"v1": "etiqueta", "v2": "mensaje"}
)
#Mostrar primeras filas
print("Primeras filas")
print(df.head(), "\n")

#Mostrar informacion general
print("Información general")
print(f"Filas: {df.shape[0]}  |  Columnas: {df.shape[1]}")
print("Tipos de datos:")
print(df.dtypes, "\n") 

#Reemplazar etiquetas por numeros
mapa = {"ham": 0, "spam": 1}
df["etiqueta_num"] = df["etiqueta"].map(mapa)

print("Etiquetas mapeadas")
print(df["etiqueta_num"].value_counts(), "\n")

#Limpiar texo
def limpia(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    texto = texto.lower()
    texto = re.sub(r"[^a-z\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

df["mensaje_limpio"] = df["mensaje"].apply(limpia)

print("Ejemplos de limpieza")
print(df[["mensaje", "mensaje_limpio"]].head(), "\n")

#  Longitud de mensajes
df["longitud"] = df["mensaje_limpio"].apply(lambda s: 0 if s == "" else len(s.split()))
print("Longitud de mensajes")
print(df[["mensaje_limpio", "longitud"]].head(), "\n")

# Palabras más comunes 
def top_palabras(serie_textos, k=10):
    tokens = " ".join(serie_textos).split()
    return Counter(tokens).most_common(k)

top_ham = top_palabras(df.loc[df["etiqueta_num"] == 0, "mensaje_limpio"], k=10)
top_spam = top_palabras(df.loc[df["etiqueta_num"] == 1, "mensaje_limpio"], k=10)

print(" Palabras más comunes en HAM")
print(top_ham, "\n")
print("Palabras más comunes en SPAM")
print(top_spam, "\n")
