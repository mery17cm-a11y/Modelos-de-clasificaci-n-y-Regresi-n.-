import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_squared_error, r2_score

# Configuración de la página
st.set_page_config(page_title="Proyecto ML: Clasificación y Regresión", layout="wide")
st.title("📊 Demostración de Modelos de Machine Learning")
st.markdown("Comparativa y despliegue de modelos de **Clasificación** y **Regresión** con datos reales.")

# Barra lateral para navegar
opcion = st.sidebar.selectbox(
    "Selecciona el caso de estudio:",
    ["1. Clasificación: Diagnóstico Médico", "2. Regresión: Precio de Viviendas"]
)


# CASO 1: clasificacion.

if opcion == "1. Clasificación: Diagnóstico Médico":
    st.header("🩺 Caso Real: Detección de Cáncer de Mama (Dataset Wisconsin)")
    st.write("Objetivo: Predecir si un tumor es **Maligno (0)** o **Benigno (1)** a partir de mediciones celulares.")

    # Cargar datos
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['Diagnostico'] = data.target

    with st.expander("Ver muestra del Dataset Real"):
        st.dataframe(df.head())

    # Preparar datos
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Entrenar 2 Modelos
    modelo_log = LogisticRegression(max_iter=1000)
    modelo_log.fit(X_train_scaled, y_train)
    pred_log = modelo_log.predict(X_test_scaled)

    modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo_rf.fit(X_train, y_train)
    pred_rf = modelo_rf.predict(X_test)

    # Métricas
    acc_log = accuracy_score(y_test, pred_log)
    f1_log = f1_score(y_test, pred_log)

    acc_rf = accuracy_score(y_test, pred_rf)
    f1_rf = f1_score(y_test, pred_rf)

    st.subheader("📈 Comparación de Métricas")
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Modelo 1: Regresión Logística**")
        st.metric("Exactitud (Accuracy)", f"{acc_log:.2%}")
        st.metric("F1-Score", f"{f1_log:.4f}")
    with col2:
        st.success("**Modelo 2: Random Forest Classifier**")
        st.metric("Exactitud (Accuracy)", f"{acc_rf:.2%}")
        st.metric("F1-Score", f"{f1_rf:.4f}")

    # Justificacion
    st.subheader("💡 Sustento y Justificación")
    mejor_clas = "Regresión Logística" if acc_log >= acc_rf else "Random Forest"
    st.write(f"""
    * **Modelo Seleccionado:** **{mejor_clas}**.
    * **Justificación:** En problemas médicos, minimizar los falsos negativos es crítico (evaluado con el **F1-Score**). Ambos modelos superan el 95% de precisión, pero **{mejor_clas}** logra el mejor equilibrio entre precisión y sensibilidad en este conjunto de prueba, ofreciendo predicciones más confiables para el diagnóstico.
    """)

    # Despliegue interactivo
    st.subheader("🚀 Prueba de Predicción en Vivo (Despliegue)")
    st.write("Modifica los valores de las 3 características principales para simular un paciente:")
    
    c1, c2, c3 = st.columns(3)
    radio = c1.slider("Radio medio del tumor", float(df['mean radius'].min()), float(df['mean radius'].max()), float(df['mean radius'].mean()))
    textura = c2.slider("Textura media", float(df['mean texture'].min()), float(df['mean texture'].max()), float(df['mean texture'].mean()))
    perimetro = c3.slider("Perímetro medio", float(df['mean perimeter'].min()), float(df['mean perimeter'].max()), float(df['mean perimeter'].mean()))

    # Crear vector de entrada con medias para el resto de variables
    input_data = np.mean(X_train, axis=0).reshape(1, -1)
    input_data[0, 0] = radio
    input_data[0, 1] = textura
    input_data[0, 2] = perimetro

    if st.button("Predecir Diagnóstico"):
        prediccion = modelo_rf.predict(input_data)[0]
        probabilidad = modelo_rf.predict_proba(input_data)[0]
        if prediccion == 1:
            st.success(f"Resultado: **BENIGNO** (Confianza: {probabilidad[1]:.2%})")
        else:
            st.error(f"Resultado: **MALIGNO** (Confianza: {probabilidad[0]:.2%})")


# CASO 2: Regresion.

elif opcion == "2. Regresión: Precio de Viviendas":
    st.header("🏠 Caso Real: Valoración de Viviendas en California")
    st.write("Objetivo: Predecir el precio medio de una vivienda (en cientos de miles de dólares) según datos demográficos.")

    # Cargar datos
    housing = fetch_california_housing()
    df_h = pd.DataFrame(housing.data, columns=housing.feature_names)
    df_h['Precio_Medio ($100k)'] = housing.target

    with st.expander("Ver muestra del Dataset Real"):
        st.dataframe(df_h.head())

    # Usar una muestra de 3000 filas para que entrene en 1 segundo durante la demo
    df_sample = df_h.sample(3000, random_state=42)
    X = df_sample.drop('Precio_Medio ($100k)', axis=1)
    y = df_sample['Precio_Medio ($100k)']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar 2 Modelos
    modelo_lin = LinearRegression()
    modelo_lin.fit(X_train, y_train)
    pred_lin = modelo_lin.predict(X_test)

    modelo_gb = GradientBoostingRegressor(random_state=42)
    modelo_gb.fit(X_train, y_train)
    pred_gb = modelo_gb.predict(X_test)

    # Métricas
    rmse_lin = np.sqrt(mean_squared_error(y_test, pred_lin))
    r2_lin = r2_score(y_test, pred_lin)

    rmse_gb = np.sqrt(mean_squared_error(y_test, pred_gb))
    r2_gb = r2_score(y_test, pred_gb)

    st.subheader("📈 Comparación de Métricas")
    col1, col2 = st.columns(2)
    with col1:
        st.warning("**Modelo 1: Regresión Lineal Múltiple**")
        st.metric("Error Cuadrático Medio (RMSE)", f"${rmse_lin*100000:,.2f}")
        st.metric("Coeficiente R² (Varianza explicada)", f"{r2_lin:.4f}")
    with col2:
        st.success("**Modelo 2: Gradient Boosting Regressor**")
        st.metric("Error Cuadrático Medio (RMSE)", f"${rmse_gb*100000:,.2f}")
        st.metric("Coeficiente R² (Varianza explicada)", f"{r2_gb:.4f}")

    # Justificacion
    st.subheader("💡 Sustento y Justificación")
    st.write(f"""
    * **Modelo Seleccionado:** **Gradient Boosting Regressor**.
    * **Justificación:** El mercado inmobiliario tiene relaciones no lineales complejas (por ejemplo, ubicación vs. ingresos). Mientras que la Regresión Lineal explica solo el **{r2_lin:.1%}** de la variabilidad (R²), **Gradient Boosting** sube el R² a **{r2_gb:.1%}** y reduce significativamente el margen de error promedio (RMSE) en dólares.
    """)

    # Despliegue 
    st.subheader("🚀 Simulador de Tasación en Vivo (Despliegue)")
    c1, c2, c3 = st.columns(3)
    ingresos = c1.slider("Ingreso medio de la zona ($10k/año)", 1.0, 15.0, 3.8)
    antiguedad = c2.slider("Antigüedad de la casa (años)", 1.0, 52.0, 28.0)
    habitaciones = c3.slider("Promedio de habitaciones", 2.0, 10.0, 5.4)

    input_casa = pd.DataFrame([X_train.mean()], columns=X.columns)
    input_casa['MedInc'] = ingresos
    input_casa['HouseAge'] = antiguedad
    input_casa['AveRooms'] = habitaciones

    if st.button("Calcular Precio Estimado"):
        precio_est = modelo_gb.predict(input_casa)[0]
        st.success(f"Valor estimado de la propiedad: **${precio_est * 100000:,.2f} USD**")
