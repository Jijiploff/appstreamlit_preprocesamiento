import streamlit as st
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import os

st.title("🚢 Ejercicio 1: Procesamiento del Dataset Titanic")
st.write("""
Este módulo procesa el dataset **Titanic (titanic.csv)**, aplicando:
- Carga del dataset con **pandas**  
- Eliminación de columnas irrelevantes como *Name*, *Ticket* o *Cabin*  
- Verificación y tratamiento de valores nulos (media o moda según el tipo de variable)  
- Codificación de las variables **Sex** y **Embarked**  
- Estandarización de las variables numéricas **Age** y **Fare**  
- División de los datos en conjuntos de **entrenamiento (70%)** y **prueba (30%)**, mostrando las dimensiones resultantes  
""")

# Ruta automática al dataset
data_path = os.path.join("datasets", "titanic.csv")

try:
    df = pd.read_csv(data_path)
    st.success(f"✅ Dataset cargado correctamente desde `{data_path}`")
except FileNotFoundError:
    st.error("❌ No se encontró el archivo 'titanic.csv' en la carpeta 'datasets'.")
    st.stop()

# Vista inicial
st.subheader("📊 Vista inicial del dataset")
st.dataframe(df.head())

# Eliminar columnas irrelevantes
df.drop(columns=['Name', 'SibSp', 'Parch', 'Ticket', 'Cabin'], inplace=True, errors='ignore')

# Valores nulos antes
st.subheader("🔍 Valores nulos antes del tratamiento")
st.write(df.isnull().sum())

# Imputación
num_cols = ['Age']
cat_cols = ['Embarked']

num_imputer = SimpleImputer(strategy='mean')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

cat_imputer = SimpleImputer(strategy='most_frequent')
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# Valores nulos después
st.subheader("✅ Valores nulos después del tratamiento")
st.write(df.isnull().sum())

# Codificación
labelencoder = LabelEncoder()
df['Sex'] = labelencoder.fit_transform(df['Sex'])
df['Embarked'] = labelencoder.fit_transform(df['Embarked'])

# Escalado
scaler = StandardScaler()
df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# División
X = df.drop(columns=['Survived']).values
y = df['Survived'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)

# Resultados
st.subheader("📐 Dimensiones del conjunto de entrenamiento y prueba")
st.write(f"**X_train:** {X_train.shape}")
st.write(f"**X_test:** {X_test.shape}")

st.subheader("🔎 Primeros 5 registros procesados")
st.dataframe(df.head())

st.success("✅ Preprocesamiento completado correctamente.")
