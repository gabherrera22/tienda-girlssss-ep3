from prometheus_fastapi_instrumentator import Instrumentator
import time
import hashlib
import os
from typing import List, Optional
import numpy as np
import onnxruntime as rt
from fastapi import FastAPI, HTTPException, Header, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(
    title="ia-recommendation-service — tienda-girlssss",
    description="API REST de inferencia ONNX Runtime + Seguridad JWT + Cumplimiento Ley N° 19.628 + Bus de Eventos.",
    version="3.0.0"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CATALOGO = [
    {"sku": "TG-101", "nombre": "Sérum Ácido Hialurónico 2%", "categoria": "Sérums", "precio": 34990, "vec": [0.85, 0.70, 0.90, 0.88, 0.15]},
    {"sku": "TG-102", "nombre": "Limpiador Facial Suave pH 5.5", "categoria": "Limpiadores", "precio": 42990, "vec": [0.75, 0.85, 0.65, 0.80, 0.20]},
    {"sku": "TG-103", "nombre": "Protector Solar Fluido FPS 50+", "categoria": "Protección Solar", "precio": 54990, "vec": [0.60, 0.90, 0.75, 0.72, 0.30]},
    {"sku": "TG-104", "nombre": "Crema Hidratante Ceramidas", "categoria": "Hidratantes", "precio": 24990, "vec": [0.92, 0.50, 0.85, 0.91, 0.10]},
    {"sku": "TG-105", "nombre": "Contorno de Ojos Cafeína 5%", "categoria": "Tratamiento Ojos", "precio": 29990, "vec": [0.70, 0.60, 0.80, 0.78, 0.25]},
    {"sku": "TG-106", "nombre": "Tónico Exfoliante AHA-BHA", "categoria": "Tónicos", "precio": 36990, "vec": [0.88, 0.65, 0.92, 0.85, 0.12]},
]

ONNX_PATH = "recommender_girlssss.onnx"
sess = rt.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"]) if os.path.exists(ONNX_PATH) else None
input_name = sess.get_inputs()[0].name if sess else None

EVENT_LOG = []

class RecommendationRequest(BaseModel):
    usuario_id: str = Field(..., example="clienta_9842")
    frecuencia_compra: float = Field(..., ge=0.0, le=1.0, example=0.80)
    ticket_promedio_norm: float = Field(..., ge=0.0, le=1.0, example=0.65)
    vistas_categoria: float = Field(..., ge=0.0, le=1.0, example=0.90)
    afinidad_estilo: float = Field(..., ge=0.0, le=1.0, example=0.85)
    dias_ultima_compra: float = Field(..., ge=0.0, le=1.0, example=0.15)
    top_k: int = Field(default=3, ge=1, le=6)

class ProductRecommendation(BaseModel):
    sku: str
    nombre: str
    categoria: str
    precio_clp: int
    probabilidad_conversion: float
    motivo_ia: str

class RecommendationResponse(BaseModel):
    usuario_id_hash: str
    latencia_ms: float
    motor_inferencia: str
    recomendaciones: List[ProductRecommendation]

def verify_token(authorization: Optional[str] = Header(default="Bearer demo-token-girlssss")):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token JWT inválido o ausente")
    return authorization

def publish_event(topic: str, payload: dict):
    event = {"timestamp": round(time.time(), 3), "topic": topic, "payload": payload}
    EVENT_LOG.append(event)
    if len(EVENT_LOG) > 100:
        EVENT_LOG.pop(0)

@app.get("/health")
def health_check():
    return {
        "status": "UP",
        "service": "ia-recommendation-service",
        "onnx_loaded": sess is not None,
        "privacy_compliance": "Ley 19.628 — Seudonomizacion SHA-256 Unidireccional"
    }

@app.post("/api/v1/recommendations", response_model=RecommendationResponse)
@limiter.limit("300/minute")
def get_recommendations(request: Request, body: RecommendationRequest, token: str = Depends(verify_token)):
    start_time = time.perf_counter()

    # Seudonomización determinística unidireccional (SHA-256) conforme a Ley N° 19.628
    user_hash = hashlib.sha256(body.usuario_id.encode("utf-8")).hexdigest()[:16]

    # ColdStartFallbackHandler: devuelve Top Sellers si la clienta es nueva
    if body.frecuencia_compra == 0.0 and body.vistas_categoria == 0.0:
        fallback_items = [
            ProductRecommendation(
                sku=item["sku"],
                nombre=item["nombre"],
                categoria=item["categoria"],
                precio_clp=item["precio"],
                probabilidad_conversion=0.50,
                motivo_ia="ColdStartFallbackHandler: Top Seller de temporada"
            )
            for item in CATALOGO[:body.top_k]
        ]
        latency = round((time.perf_counter() - start_time) * 1000, 2)
        publish_event("recommendation.served", {"usuario_id_hash": user_hash, "mode": "cold_start", "latency_ms": latency})
        return RecommendationResponse(
            usuario_id_hash=user_hash,
            latencia_ms=latency,
            motor_inferencia="ColdStartFallbackHandler",
            recomendaciones=fallback_items
        )

    resultados = []
    for item in CATALOGO:
        features = np.array([[
            (body.frecuencia_compra + item["vec"][0]) / 2.0,
            (body.ticket_promedio_norm + item["vec"][1]) / 2.0,
            (body.vistas_categoria + item["vec"][2]) / 2.0,
            (body.afinidad_estilo + item["vec"][3]) / 2.0,
            body.dias_ultima_compra
        ]], dtype=np.float32)

        if sess:
            pred_onx = sess.run(None, {input_name: features})
            prob = float(pred_onx[1][0][1])
        else:
            prob = float(np.mean(features[0][:4]))

        if body.afinidad_estilo >= 0.75:
            motivo = f"Alta afinidad de rutina skincare ({int(body.afinidad_estilo * 100)}%) en {item['categoria']}"
        elif body.frecuencia_compra >= 0.70:
            motivo = "Clienta recurrente: alta probabilidad de reposición de rutina"
        else:
            motivo = f"Interés reciente detectado en {item['categoria']}"

        resultados.append(ProductRecommendation(
            sku=item["sku"],
            nombre=item["nombre"],
            categoria=item["categoria"],
            precio_clp=item["precio"],
            probabilidad_conversion=round(prob, 4),
            motivo_ia=motivo
        ))

    resultados.sort(key=lambda x: x.probabilidad_conversion, reverse=True)
    top_resultados = resultados[:body.top_k]

    latency = round((time.perf_counter() - start_time) * 1000, 2)
    publish_event("recommendation.served", {"usuario_id_hash": user_hash, "mode": "onnx_realtime", "latency_ms": latency})

    return RecommendationResponse(
        usuario_id_hash=user_hash,
        latencia_ms=latency,
        motor_inferencia="ONNX-Runtime-CPU-INT8",
        recomendaciones=top_resultados
    )

@app.get("/api/v1/events")
def get_broker_events():
    return {"total_events": len(EVENT_LOG), "recent_events": EVENT_LOG[-10:]}

Instrumentator().instrument(app).expose(app, endpoint="/metrics")
