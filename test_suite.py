from fastapi.testclient import TestClient
from api_main import app

client = TestClient(app)
HEADERS = {"Authorization": "Bearer demo-token-girlssss"}

def test_01_health_check():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "UP"

def test_02_auth_missing_token():
    r = client.post("/api/v1/recommendations", json={}, headers={"Authorization": ""})
    assert r.status_code == 401

def test_03_valid_inference_top3():
    payload = {"usuario_id": "u1", "frecuencia_compra": 0.8, "ticket_promedio_norm": 0.7, "vistas_categoria": 0.9, "afinidad_estilo": 0.85, "dias_ultima_compra": 0.1, "top_k": 3}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert len(r.json()["recomendaciones"]) == 3

def test_04_pseudonymization_ley_19628():
    payload = {"usuario_id": "rut_18456123_9", "frecuencia_compra": 0.5, "ticket_promedio_norm": 0.5, "vistas_categoria": 0.5, "afinidad_estilo": 0.5, "dias_ultima_compra": 0.2}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert "rut_18456123_9" not in str(r.json())
    assert len(r.json()["usuario_id_hash"]) == 16

def test_05_cold_start_fallback():
    payload = {"usuario_id": "nueva_clienta", "frecuencia_compra": 0.0, "ticket_promedio_norm": 0.0, "vistas_categoria": 0.0, "afinidad_estilo": 0.0, "dias_ultima_compra": 1.0}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["motor_inferencia"] == "ColdStartFallbackHandler"

def test_06_sla_latency_under_200ms():
    payload = {"usuario_id": "u2", "frecuencia_compra": 0.9, "ticket_promedio_norm": 0.8, "vistas_categoria": 0.85, "afinidad_estilo": 0.9, "dias_ultima_compra": 0.05}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert r.json()["latencia_ms"] < 200.0

def test_07_validation_out_of_range():
    payload = {"usuario_id": "u3", "frecuencia_compra": 1.5, "ticket_promedio_norm": 0.5, "vistas_categoria": 0.5, "afinidad_estilo": 0.5, "dias_ultima_compra": 0.2}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert r.status_code == 422

def test_08_ranking_order_descending():
    payload = {"usuario_id": "u4", "frecuencia_compra": 0.7, "ticket_promedio_norm": 0.6, "vistas_categoria": 0.8, "afinidad_estilo": 0.75, "dias_ultima_compra": 0.2, "top_k": 5}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    probs = [item["probabilidad_conversion"] for item in r.json()["recomendaciones"]]
    assert probs == sorted(probs, reverse=True)

def test_09_interpretability_field_present():
    payload = {"usuario_id": "u5", "frecuencia_compra": 0.8, "ticket_promedio_norm": 0.7, "vistas_categoria": 0.9, "afinidad_estilo": 0.9, "dias_ultima_compra": 0.1}
    r = client.post("/api/v1/recommendations", json=payload, headers=HEADERS)
    assert len(r.json()["recomendaciones"][0]["motivo_ia"]) > 10

def test_10_event_bus_logging():
    r = client.get("/api/v1/events")
    assert r.status_code == 200
    assert r.json()["total_events"] >= 1
