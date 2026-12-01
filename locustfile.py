import random
from locust import HttpUser, task, between

class TiendaGirlssssUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict_recommendations(self):
        payload = {
            "usuario_id": f"clienta_{random.randint(1000, 9999)}",
            "frecuencia_compra": round(random.uniform(0.1, 0.95), 2),
            "ticket_promedio_norm": round(random.uniform(0.2, 0.90), 2),
            "vistas_categoria": round(random.uniform(0.1, 0.99), 2),
            "afinidad_estilo": round(random.uniform(0.3, 0.95), 2),
            "dias_ultima_compra": round(random.uniform(0.05, 0.80), 2),
            "top_k": 3
        }
        headers = {"Authorization": "Bearer demo-token-girlssss"}
        self.client.post("/api/v1/recommendations", json=payload, headers=headers)
