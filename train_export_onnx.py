import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# 1. Generación de dataset sintético basado en feedback implícito de tienda-girlssss
np.random.seed(42)
N_SAMPLES = 5000

# Variables: [frecuencia_compra, ticket_promedio_norm, vistas_categoria, afinidad_estilo, dias_ultima_compra]
X = np.random.rand(N_SAMPLES, 5).astype(np.float32)
score = (0.35 * X[:, 0] + 0.20 * X[:, 1] + 0.25 * X[:, 2] + 0.30 * X[:, 3] - 0.15 * X[:, 4])
y = (score > 0.48).astype(np.int64)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Entrenamiento del modelo predictivo
model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# 3. Evaluación de métricas de calidad
y_pred = model.predict(X_test)
metrics = {
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 4),
    "recall": round(float(recall_score(y_test, y_pred)), 4),
    "f1_score": round(float(f1_score(y_test, y_pred)), 4)
}

with open("model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# 4. Exportación a formato ONNX Runtime
initial_type = [("float_input", FloatTensorType([None, 5]))]
onnx_model = convert_sklearn(model, initial_types=initial_type, options={id(model): {"zipmap": False}})

with open("recommender_girlssss.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("✅ Modelo entrenado y exportado a recommender_girlssss.onnx")
print("📊 Métricas:", metrics)
