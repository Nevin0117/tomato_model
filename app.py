import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os
from datetime import datetime


st.set_page_config(page_title="Tomato Madurez IA", page_icon="Tomato", layout="centered")
st.title("Detector de Maduración de Tomates")


# Modelo
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('modelo_tomate.h5')

model = load_model()
class_names = ['Verde', 'Pintón', 'Maduro']
colors = ['green', 'orange', 'red']

# MAGIA
def predict(img):
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr, verbose=0)[0]
    idx = np.argmax(pred)
    return class_names[idx], pred[idx] * 100

# Barra lateral
with st.sidebar:
    st.header("Configuración")
    operador = st.text_input("Operador", "LuisVendeHumo")
    lote = st.text_input("Lote", "Lote-001")
    st.markdown("---")
    if st.button("Borrar todos los registros"):
        for f in ["registros.csv", "imagenes"]:
            if os.path.exists(f):
                if os.path.isfile(f):
                    os.remove(f)
                else:
                    import shutil
                    shutil.rmtree(f)
        st.success("success", "Registros borrados")
        st.rerun()

# ===================== CÁMARA =====================
foto = st.camera_input("Toma una foto del tomate")

if foto:
    img = Image.open(foto)
    st.image(img, use_container_width=True)

    with st.spinner("Analizando madurez..."):
        label, conf = predict(img)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"### **{label}**")
    with c2:
        st.metric("Confianza", f"{conf:.1f}%")

    st.progress(float (conf / 100))
    st.markdown(f"<h2 style='color:{colors[class_names.index(label)]};'>→ {label.upper()}</h2>", 
                unsafe_allow_html=True)

    if st.button("Guardar registro", type="primary"):
        os.makedirs("imagenes", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"imagenes/{ts}.jpg"
        img.save(path)

        reg = {
            "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Operador": operador,
            "Lote": lote,
            "Madurez": label,
            "Confianza_%": round(conf, 2),
            "Foto": path
        }

        df = pd.DataFrame([reg])
        if os.path.exists("registros.csv"):
            df.to_csv("registros.csv", mode="a", header=False, index=False)
        else:
            df.to_csv("registros.csv", index=False)
        st.success("Guardado!")

# ===================== HISTÓRICO =====================
st.markdown("---")
st.subheader("Histórico de análisis")

if os.path.exists("registros.csv"):
    df = pd.read_csv("registros.csv")
    st.dataframe(df, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total", len(df))
    c2.metric("Confianza promedio", f"{df['Confianza_%'].mean():.1f}%")
    c3.metric("Más frecuente", df['Madurez'].mode()[0])

    csv = df.to_csv(index=False).encode()
    st.download_button(
        "Descargar CSV",
        csv,
        f"tomates_{datetime.now().strftime('%Y%m%d')}.csv",
        "text/csv"
    )
else:
    st.info("Aún no hay registros. Toma la primera foto")

st.caption("Modelo entrenado con 1094 imágenes → 92.04% precisión en test")