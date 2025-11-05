import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# -------------------------------------------------------------
# 🎓 Título
# -------------------------------------------------------------
st.title("📊 Ejercicio 2: Procesamiento del Dataset Student Alcohol Consumption")
st.write("""
Este módulo procesa el dataset **Student Alcohol Consumption (student-mat.csv)**, aplicando:
- Eliminación de duplicados  
- Codificación One Hot de variables categóricas  
- Normalización de variables numéricas  
- División en conjuntos de entrenamiento y prueba  
- Análisis de correlación entre notas G1, G2 y G3  
""")

# -------------------------------------------------------------
# 📁 Cargar dataset automáticamente desde la carpeta /datasets
# -------------------------------------------------------------
data_path = os.path.join("datasets", "student-mat.csv")

try:
    df = pd.read_csv(data_path)
    st.success(f"✅ Dataset cargado correctamente desde `{data_path}`")
except FileNotFoundError:
    st.error("❌ No se encontró el archivo 'student-mat.csv' en la carpeta 'datasets'.")
    st.stop()

st.subheader(" Vista inicial del dataset")
st.write("Dimensiones iniciales:", df.shape)
st.dataframe(df.head())

st.subheader(" Eliminación de duplicados")
duplicados = df.duplicated().sum()
st.write(f" Registros duplicados encontrados: **{duplicados}**")

df.drop_duplicates(inplace=True)

cat_cols = df.select_dtypes(include=['object']).columns
num_cols = df.select_dtypes(include=['int64']).columns

st.write("**Variables categóricas:**", list(cat_cols))
st.write("**Variables numéricas:**", list(num_cols))

st.subheader(" Codificación One Hot de variables categóricas")

ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(drop='first', sparse_output=False), cat_cols)],
    remainder='passthrough'
)

df_encoded = ct.fit_transform(df)

encoded_col_names = ct.get_feature_names_out()
df_encoded = pd.DataFrame(df_encoded, columns=encoded_col_names)

st.dataframe(df_encoded.head())

st.subheader("⚖️ Estandarización de variables numéricas")

st.write("Columnas a escalar: **age**, **absences**, **G1**, **G2**")

scaler = StandardScaler()
cols_to_scale = ['remainder__age', 'remainder__absences', 'remainder__G1', 'remainder__G2']

df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])

st.dataframe(df_encoded.head())

st.subheader("División en entrenamiento y prueba")

X = df_encoded.drop(columns=['remainder__G3'])
y = df_encoded['remainder__G3']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

st.write(f"**X_train:** {X_train.shape}")
st.write(f"**X_test:** {X_test.shape}")

st.subheader("📈 Correlación entre notas G1, G2 y G3")

corr = df[['G1', 'G2', 'G3']].corr()
st.write(corr)

st.success("✅ Procesamiento del dataset completado con éxito.")
