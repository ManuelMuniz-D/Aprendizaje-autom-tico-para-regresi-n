import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# 1. CARGA Y EXPLORACIÓN DE DATOS
# ==========================================
# Como scikit-learn reciente quitó load_boston(), lo cargamos desde la fuente oficial
url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(url, sep=r"\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

columnas = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
df = pd.DataFrame(data, columns=columnas)
df['MEDV'] = target

print("Dimensiones del dataset:", df.shape)
print("Valores nulos totales:", df.isnull().sum().sum())
print("\nPrimeras filas:")
print(df.head())

# Gráfica 1: Distribución del precio y dispersión con RM y LSTAT (Captura 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df['MEDV'], bins=25, kde=True, ax=axes[0], color='steelblue')
axes[0].set_title('Distribución del Precio (MEDV)')

sns.scatterplot(x=df['RM'], y=df['MEDV'], ax=axes[1], alpha=0.7)
axes[1].set_title('Habitaciones (RM) vs Precio')

sns.scatterplot(x=df['LSTAT'], y=df['MEDV'], ax=axes[2], alpha=0.7, color='coral')
axes[2].set_title('Estatus Bajo (LSTAT) vs Precio')
plt.tight_layout()
plt.show()

# ==========================================
# 2. RELEVANCIA DE ATRIBUTOS Y DIVISIÓN DE DATOS (CRITERIO 1)
# ==========================================
correlaciones = df.corr()['MEDV'].sort_values(ascending=False)
print("\n--- Correlación de cada variable con el precio (MEDV) ---")
print(correlaciones.round(3))

# Gráfica 2: Mapa de calor de correlaciones (Captura 2)
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
plt.title("Matriz de Correlación - Boston Housing")
plt.tight_layout()
plt.show()

# Seleccionamos las 8 variables con mayor relación y evitamos colinealidad redundante (ej. RAD con TAX)
variables_elegidas = ['RM', 'LSTAT', 'PTRATIO', 'INDUS', 'NOX', 'TAX', 'CRIM', 'DIS']
X = df[variables_elegidas]
y = df['MEDV']

# División en Entrenamiento (70%), Validación (15%) y Prueba (15%)
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.1765, random_state=42)

print(f"\nDivisión de datos -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# Estandarizamos los datos para la regresión lineal múltiple (ajustando solo con Train)
scaler = StandardScaler()
X_train_esc = scaler.fit_transform(X_train)
X_val_esc = scaler.transform(X_val)
X_test_esc = scaler.transform(X_test)

# ==========================================
# 3. ENTRENAMIENTO Y AJUSTE DE MODELOS (CRITERIO 2)
# ==========================================

# --- Modelo 1: Regresión Lineal Simple (usando RM por ser la de mayor correlación positiva) ---
modelo_simple = LinearRegression()
modelo_simple.fit(X_train[['RM']], y_train)
pred_val_simple = modelo_simple.predict(X_val[['RM']])
pred_test_simple = modelo_simple.predict(X_test[['RM']])

# --- Modelo 2: Regresión Lineal Múltiple (con las 8 variables estandarizadas) ---
modelo_multiple = LinearRegression()
modelo_multiple.fit(X_train_esc, y_train)
pred_val_multiple = modelo_multiple.predict(X_val_esc)
pred_test_multiple = modelo_multiple.predict(X_test_esc)

# --- Modelo 3: Árbol de Regresión con ajuste de hiperparámetros (GridSearchCV) ---
parametros_arbol = {
    'max_depth': [3, 4, 5, 6, 7],
    'min_samples_split': [5, 10, 15, 20],
    'min_samples_leaf': [2, 4, 6]
}
grid_arbol = GridSearchCV(DecisionTreeRegressor(random_state=42), parametros_arbol, cv=5, scoring='r2')
grid_arbol.fit(X_train, y_train)

mejor_arbol = grid_arbol.best_estimator_
pred_val_arbol = mejor_arbol.predict(X_val)
pred_test_arbol = mejor_arbol.predict(X_test)
print("\nMejores parámetros encontrados para el Árbol:", grid_arbol.best_params_)

# --- Modelo Extra (Criterio 4): Random Forest para comparar contra el árbol simple ---
modelo_rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)
modelo_rf.fit(X_train, y_train)
pred_val_rf = modelo_rf.predict(X_val)
pred_test_rf = modelo_rf.predict(X_test)

# ==========================================
# 4. EVALUACIÓN Y COMPARACIÓN DE RESULTADOS (CRITERIO 3)
# ==========================================
def calcular_metricas(nombre, y_real_val, y_pred_val, y_real_test, y_pred_test):
    return {
        'Modelo': nombre,
        'Val_RMSE': round(np.sqrt(mean_squared_error(y_real_val, y_pred_val)), 3),
        'Val_R2': round(r2_score(y_real_val, y_pred_val), 3),
        'Test_RMSE': round(np.sqrt(mean_squared_error(y_real_test, y_pred_test)), 3),
        'Test_MAE': round(mean_absolute_error(y_real_test, y_pred_test), 3),
        'Test_R2': round(r2_score(y_real_test, y_pred_test), 3)
    }

tabla_resultados = pd.DataFrame([
    calcular_metricas("1. Regresión Lineal Simple (RM)", y_val, pred_val_simple, y_test, pred_test_simple),
    calcular_metricas("2. Regresión Lineal Múltiple", y_val, pred_val_multiple, y_test, pred_test_multiple),
    calcular_metricas("3. Árbol de Regresión (Ajustado)", y_val, pred_val_arbol, y_test, pred_test_arbol),
    calcular_metricas("4. Random Forest (Extra)", y_val, pred_val_rf, y_test, pred_test_rf)
])

print("\n=== TABLA COMPARATIVA DE RESULTADOS ===")
print(tabla_resultados.to_string(index=False))

# Gráfica 3: Valores Reales vs Predichos en Test (Captura 3)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
modelos_graf = [
    ("Regresión Múltiple", pred_test_multiple, "royalblue"),
    ("Árbol de Regresión", pred_test_arbol, "darkorange"),
    ("Random Forest", pred_test_rf, "seagreen")
]

for ax, (titulo, preds, color) in zip(axes, modelos_graf):
    ax.scatter(y_test, preds, alpha=0.7, color=color)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel("Precio Real (MEDV)")
    ax.set_ylabel("Precio Predicho")
    ax.set_title(titulo)

plt.tight_layout()
plt.show()

# Gráfica 4: Visualización de los primeros niveles del Árbol de Regresión (Captura 4)
plt.figure(figsize=(16, 8))
plot_tree(mejor_arbol, max_depth=3, feature_names=variables_elegidas, filled=True, rounded=True, fontsize=9)
plt.title("Estructura del Árbol de Regresión (Primeros 3 niveles)")
plt.show()

# ==========================================
# 5. TAREA ADICIONAL: ANÁLISIS POR ZONA URBANA VS SUBURBANA (CRITERIO 4)
# ==========================================
print("\n=== ESTUDIO ADICIONAL POR TIPO DE ZONA (ZN) ===")
df_suburbano = df[df['ZN'] > 0]   # Zonas residenciales con lotes amplios
df_urbano = df[df['ZN'] == 0]     # Zonas urbanas más densas

for nombre_zona, sub_df in [("Zona Suburbana (ZN > 0)", df_suburbano), ("Zona Urbana Densa (ZN == 0)", df_urbano)]:
    Xz = sub_df[variables_elegidas]
    yz = sub_df['MEDV']
    Xz_train, Xz_test, yz_train, yz_test = train_test_split(Xz, yz, test_size=0.2, random_state=42)
    
    rf_zona = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_zona.fit(Xz_train, yz_train)
    pred_zona = rf_zona.predict(Xz_test)
    
    rmse_z = np.sqrt(mean_squared_error(yz_test, pred_zona))
    r2_z = r2_score(yz_test, pred_zona)
    print(f"{nombre_zona:28s} | Registros: {len(sub_df):3d} | RMSE: {rmse_z:.3f} | R2: {r2_z:.3f}")