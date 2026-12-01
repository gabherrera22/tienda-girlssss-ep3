import os
import json
import requests
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Dashboard IA - tienda-girlssss", page_icon="🛍️", layout="wide")
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("🛍️ Panel Ejecutivo de Recomendación IA — tienda-girlssss")
st.markdown("**Ecosistema Spring Boot + FastAPI ONNX Runtime • AWS Cloud • Ley N° 19.628**")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Meta Conversión", "3.5%", "+2.0% vs Base (1.5%)")
col2.metric("Ticket Promedio (AOV)", "$32.200 CLP", "+15% proyectado")
col3.metric("SLA Latencia (P95)", "< 200 ms", "Circuit Breaker 150 ms")
col4.metric("Presupuesto Cloud AWS", "$448 USD/mes", "Bajo tope $500 USD")

st.divider()

left_col, right_col = st.columns([1, 1.5])

with left_col:
    st.subheader("🎛️ Simulador de Inferencia en Tiempo Real")
    usuario_id = st.text_input("ID de Clienta (se aplicará SHA-256):", value="clienta_gabriela_01")
    frecuencia = st.slider("Frecuencia de Compra Histórica", 0.0, 1.0, 0.82)
    ticket = st.slider("Ticket Promedio Normalizado", 0.0, 1.0, 0.70)
    vistas = st.slider("Interacción en Catálogo (Clickstream)", 0.0, 1.0, 0.90)
    afinidad = st.slider("Afinidad de Estilo", 0.0, 1.0, 0.88)
    recencia = st.slider("Recencia (Días desde última compra)", 0.0, 1.0, 0.15)
    top_k = st.selectbox("Cantidad de Productos (Top-K)", [3, 4, 5], index=0)

    ejecutar = st.button("🚀 Ejecutar Recomendación en Vivo", type="primary", use_container_width=True)

with right_col:
    st.subheader("📊 Resultados e Interpretabilidad Comercial")
    if ejecutar:
        payload = {
            "usuario_id": usuario_id,
            "frecuencia_compra": frecuencia,
            "ticket_promedio_norm": ticket,
            "vistas_categoria": vistas,
            "afinidad_estilo": afinidad,
            "dias_ultima_compra": recencia,
            "top_k": top_k
        }
        headers = {"Authorization": "Bearer demo-token-girlssss"}
        try:
            res = requests.post(f"{API_URL}/api/v1/recommendations", json=payload, headers=headers, timeout=5)
            if res.status_code == 200:
                data = res.json()
                st.success(f"Inferencia en **{data['latencia_ms']} ms** | Motor: `{data['motor_inferencia']}` | Hash: `{data['usuario_id_hash']}`")
                df_rec = pd.DataFrame(data["recomendaciones"])
                st.dataframe(df_rec, use_container_width=True)

                fig = px.bar(
                    df_rec,
                    x="nombre",
                    y="probabilidad_conversion",
                    color="categoria",
                    title="Probabilidad de Conversión por Producto Recomendado",
                    labels={"nombre": "Producto", "probabilidad_conversion": "Probabilidad"}
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.error(f"Error HTTP {res.status_code}: {res.text}")
        except Exception as e:
            st.error(f"Error de conexión con API ({API_URL}): {e}")
    else:
        st.info("Configura los parámetros a la izquierda y presiona **Ejecutar Recomendación en Vivo**.")

st.divider()

m_col1, m_col2 = st.columns(2)
with m_col1:
    st.subheader("🎯 Métricas de Calidad del Modelo")
    if os.path.exists("model_metrics.json"):
        with open("model_metrics.json", encoding="utf-8") as f:
            metrics = json.load(f)
        st.table(pd.DataFrame(list(metrics.items()), columns=["Métrica", "Valor"]))
    else:
        st.write("Ejecuta `train_export_onnx.py` para cargar métricas.")

with m_col2:
    st.subheader("📨 Bus de Mensajes (Eventos Asíncronos)")
    try:
        ev_res = requests.get(f"{API_URL}/api/v1/events", timeout=2)
        if ev_res.status_code == 200:
            events = ev_res.json().get("recent_events", [])
            st.json(events[-3:] if events else {"info": "Sin eventos aún"})
    except Exception:
        st.write("Bus de eventos en espera de conexión.")
