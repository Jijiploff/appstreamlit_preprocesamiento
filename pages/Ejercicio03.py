# =============================================
# Ejercicio 3 - Dataset "Iris" con Streamlit
# =============================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ---- Configuración inicial ----
st.set_page_config(page_title="Análisis del dataset Iris", layout="centered")

st.title("🌺 Ejercicio 3: Procesamiento del Dataset Iris")
st.write("""
Este módulo trabaja con el dataset **Iris**, disponible en *scikit-learn*, aplicando:
- Carga del dataset desde **sklearn.datasets**  
- Conversión a un **DataFrame** con nombres de columnas  
- Estandarización de las características mediante **StandardScaler()**  
- División del dataset en conjuntos de **entrenamiento (70%)** y **prueba (30%)**  
- Visualización de la distribución de dos características (**sepal length** vs **petal length**) diferenciadas por clase (*target*) utilizando **matplotlib**  
""")

iris = load_iris()

df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["target"] = iris.target
df["species"] = df["target"].apply(lambda i: iris.target_names[i])

st.subheader("🌼 Dataset original")
st.dataframe(df.head())

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[iris.feature_names])

df_scaled = pd.DataFrame(scaled_features, columns=iris.feature_names)
df_scaled["target"] = df["target"]
df_scaled["species"] = df["species"]

st.subheader("🌼 Dataset estandarizado")
st.dataframe(df_scaled.head())

st.subheader("🌼 Estadisticas Descriptivas")
st.dataframe(df_scaled.describe())

X = df_scaled[iris.feature_names]
y = df_scaled["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

st.subheader("🌼División de datos en entrenamiento y prueba")
st.write("**Dimensiones de los conjuntos:**")
st.write(f" X_train (70%): {X_train.shape}")
st.write(f" X_test (30%): {X_test.shape}")

st.subheader("🌼 Gráfico de dispersión: Sepal Length vs Petal Length")

fig, ax = plt.subplots(figsize=(8, 6))
for i, species in enumerate(iris.target_names):
    subset = df_scaled[df_scaled["species"] == species]
    ax.scatter(
        subset["sepal length (cm)"],
        subset["petal length (cm)"],
        label=species
    )

ax.set_title("Distribución de Iris: Sepal Length vs Petal Length")
ax.set_xlabel("Sepal length (cm)")
ax.set_ylabel("Petal length (cm)")
ax.legend(title="Especie")
ax.grid(True)

st.pyplot(fig)
