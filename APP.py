# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 13:32:03 2025

@author: pperez
"""

import streamlit as st
import numpy as np
import joblib

# -----------------------
# Configuración de la página
# -----------------------
st.set_page_config(
    page_title="Predicción de Ovocitos",
    page_icon="🧬",
    layout="centered"
)

# -----------------------
# Cargar el modelo
# -----------------------
@st.cache_resource
def load_model():
    return joblib.load("modelo_ovocitos.pkl")  # <-- tu archivo .pkl

model = load_model()

# -----------------------
# Interfaz de la aplicación
# -----------------------
st.title("🧬 Predicción del Nº de Ovocitos")
st.markdown(
    """
    Esta aplicación estima el **número esperado de ovocitos**  
    a partir de **Edad** y **AMH**, usando un modelo de *Random Forest*.

    ⚠️ Herramienta **orientativa**, no diagnóstica.
    """
)

# -----------------------
# Inputs del usuario
# -----------------------
edad = st.number_input(
    "Edad (años)",
    min_value=18,
    max_value=50,
    value=35,
    step=1
)

amh = st.number_input(
    "AMH",
    min_value=0.0,
    max_value=10.0,
    value=2.0,
    step=0.1,
    format="%.2f"
)

# -----------------------
# Predicción
# -----------------------
if st.button("🔍 Calcular estimación"):
    X_new = np.array([[edad, amh]])
    pred = model.predict(X_new)[0]

    st.success(f"📊 Nº estimado de ovocitos: **{pred:.1f}**")

    st.markdown(
        """
        **Interpretación clínica:**
        - Estimación media del modelo
        - Error medio aproximado: **±2.8 ovocitos**
        - La respuesta real puede variar según protocolo y factores individuales
        """
    )

# -----------------------
# Métricas del modelo
# -----------------------
with st.expander("📈 Ver métricas del modelo"):
    st.write(
        """
        **Modelo:** Random Forest  
        **n_estimators:** 900  
        **max_depth:** 4  

        **MAE:** 2.85  
        **RMSE:** 4.02  
        **R²:** 0.55
        """
    )
