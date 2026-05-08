import pandas as pd
import joblib
import os
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. CARGA Y CONFIGURACIÓN DE DATOS
# ==========================================
directorio_actual = os.path.dirname(os.path.abspath(__file__))
ruta_train = os.path.join(directorio_actual, '..', 'data', 'Entrenamiento_RRHH.csv')
ruta_estres = os.path.join(directorio_actual, '..', 'data', 'prueba_estres_rh.csv')
ruta_modelo = os.path.join(directorio_actual, '..', 'models', 'modelo_rh.pkl')
ruta_metricas = os.path.join(directorio_actual, '..', 'models', 'metricas.json')

print("📥 Cargando conjuntos de datos...")
df_completo = pd.read_csv(ruta_train)
df_estres = pd.read_csv(ruta_estres)

# ==========================================
# 2. SEPARACIÓN DE CONJUNTOS (80/20)
# ==========================================
X_train, X_test_rutina, y_train, y_test_rutina = train_test_split(
    df_completo['Texto'], df_completo['Clase'], test_size=0.20, random_state=42
)
X_test_estres = df_estres['Texto']
y_test_estres = df_estres['Clase']

# ==========================================
# 3. ENTRENAMIENTO DEL PIPELINE NLP
# ==========================================
modelo = Pipeline([
    ('vectorizador', TfidfVectorizer(ngram_range=(1, 2), strip_accents='unicode')),
    ('clasificador', LogisticRegression(C=10, random_state=42, max_iter=1000))
])

print(f"🧠 Entrenando la IA con {len(X_train)} registros...")
modelo.fit(X_train, y_train)

joblib.dump(modelo, ruta_modelo)
print("💾 Modelo almacenado con éxito.")

# ==========================================
# 4. EVALUACIÓN Y MÉTRICAS
# ==========================================
y_pred_rutina = modelo.predict(X_test_rutina)
acc_rutina = accuracy_score(y_test_rutina, y_pred_rutina)
f1_rutina = f1_score(y_test_rutina, y_pred_rutina, average='weighted')

y_pred_estres = modelo.predict(X_test_estres)
acc_estres = accuracy_score(y_test_estres, y_pred_estres)
f1_estres = f1_score(y_test_estres, y_pred_estres, average='weighted')

print("-" * 50)
print(f"🎯 Rutina -> Accuracy: {acc_rutina * 100:.2f}% | F1-Score: {f1_rutina * 100:.2f}%")
print(f"🚨 Estrés -> Accuracy: {acc_estres * 100:.2f}% | F1-Score: {f1_estres * 100:.2f}%")
print("-" * 50)

# ==========================================
# 5. EXPORTACIÓN DE RESULTADOS
# ==========================================
metricas = {
    "accuracy_rutina": round(acc_rutina * 100, 2),
    "f1_rutina": round(f1_rutina * 100, 2),
    "accuracy_estres": round(acc_estres * 100, 2),
    "f1_estres": round(f1_estres * 100, 2)
}

with open(ruta_metricas, 'w') as archivo_json:
    json.dump(metricas, archivo_json)

print("📊 Métricas exportadas.")