import os, json, requests, pandas as pd, plotly.express as px, streamlit as st
st.set_page_config(page_title="Panel Ejecutivo IA - tienda-girlssss", layout="wide")
API_URL = os.getenv("API_URL", "http://localhost:8000")
st.markdown('''<style>.stApp{background-color:#fafafa;color:#18181b;}h1,h2,h3{color:#881337!important;}div[data-testid="stMetric"]{background:#fff;border:1px solid #e4e4e7;border-left:4px solid #881337;padding:16px;border-radius:8px;}div.stButton>button[kind="primary"]{background-color:#881337;border-color:#881337;color:#fff;}</style>''', unsafe_allow_html=True)
st.title("Panel Ejecutivo de Recomendación IA — tienda-girlssss")
st.caption("ARQUITECTURA MICROSERVICIOS SPRING BOOT + FASTAPI ONNX RUNTIME  |  AWS CLOUD  |  CUMPLIMIENTO LEY N° 19.628")
c1,c2,c3,c4=st.columns(4)
c1.metric("Meta de Conversión","3.5%","+2.0% vs Base (1.5%)")
c2.metric("Ticket Promedio (AOV)","$32.200 CLP","+15% proyectado")
c3.metric("SLA Latencia (P95)","< 200 ms","Circuit Breaker 150 ms")
c4.metric("Presupuesto Cloud AWS","$448 USD/mes","Bajo tope $500 USD")
st.divider()
l,r=st.columns([1,1.5])
with l:
    st.subheader("Simulador de Inferencia en Tiempo Real")
    uid=st.text_input("Identificador de Clienta (Seudonomización SHA-256):",value="clienta_gabriela_01")
    fr=st.slider("Frecuencia de Compra Histórica",0.0,1.0,0.82)
    tk=st.slider("Ticket Promedio Normalizado",0.0,1.0,0.70)
    vi=st.slider("Interacción en Catálogo (Clickstream)",0.0,1.0,0.90)
    af=st.slider("Afinidad de Tipo de Piel / Rutina",0.0,1.0,0.88)
    rc=st.slider("Recencia (Días desde última compra)",0.0,1.0,0.15)
    top_k=st.selectbox("Cantidad de Productos (Top-K)",[3,4,5],index=0)
    go=st.button("Ejecutar Recomendación en Vivo",type="primary",use_container_width=True)
with r:
    st.subheader("Resultados e Interpretabilidad Comercial")
    if go:
        res=requests.post(f"{API_URL}/api/v1/recommendations",json={"usuario_id":uid,"frecuencia_compra":fr,"ticket_promedio_norm":tk,"vistas_categoria":vi,"afinidad_estilo":af,"dias_ultima_compra":rc,"top_k":top_k},headers={"Authorization":"Bearer demo-token-girlssss"},timeout=5)
        if res.status_code==200:
            d=res.json()
            st.success(f"Inferencia en **{d['latencia_ms']} ms**  |  Motor: `{d['motor_inferencia']}`  |  Hash: `{d['usuario_id_hash']}`")
            df=pd.DataFrame(d["recomendaciones"])
            st.dataframe(df,use_container_width=True)
            fig=px.bar(df,x="nombre",y="probabilidad_conversion",color="categoria",color_discrete_sequence=["#881337","#be123c","#18181b","#71717a","#b45309"],title="Probabilidad de Conversión por Producto Recomendado",labels={"nombre":"Producto","probabilidad_conversion":"Probabilidad"})
            fig.update_layout(plot_bgcolor="#ffffff",paper_bgcolor="#ffffff",font_color="#18181b")
            st.plotly_chart(fig,use_container_width=True)
    else:
        st.info("Configure los parámetros a la izquierda y presione Ejecutar Recomendación en Vivo.")
st.divider()
m1,m2=st.columns(2)
with m1:
    st.subheader("Métricas de Calidad del Modelo")
    if os.path.exists("model_metrics.json"):
        st.table(pd.DataFrame(list(json.load(open("model_metrics.json")).items()),columns=["Métrica","Valor"]))
with m2:
    st.subheader("Bus de Mensajes (Eventos Asíncronos)")
    ev=requests.get(f"{API_URL}/api/v1/events",timeout=2).json().get("recent_events",[])
    st.dataframe(pd.json_normalize(ev[-5:]) if ev else pd.DataFrame([{"Estado":"Sin eventos"}]),use_container_width=True)
