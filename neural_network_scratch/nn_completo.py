from scipy import stats
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# FUNCIONES DE ACTIVACIÓN
# ============================================================

sigmoid = (
    lambda x: 1 / (1 + np.exp(-x)),
    lambda x: x * (1 - x)
)

def derivada_relu(x):
    x[x <= 0] = 0
    x[x > 0] = 1
    return x

relu = (
    lambda x: x * (x > 0),
    lambda x: derivada_relu(x)
)

# ============================================================
# FUNCIÓN MSE (MEAN SQUARED ERROR)
# ============================================================

def mse(Ypredich, Yreal):
    # Calculamos el error cuadrático medio
    error = (np.array(Ypredich) - np.array(Yreal)) ** 2
    error_promedio = np.mean(error)
    
    # Derivada del error (para backpropagation)
    derivada = np.array(Ypredich) - np.array(Yreal)
    
    return (error_promedio, derivada)

# ============================================================
# CLASE CAPA
# ============================================================

class capa():
    def __init__(self, n_neuronas_capa_anterior, n_neuronas, funcion_act):
        self.funcion_act = funcion_act
        self.b = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, 
                          size=n_neuronas).reshape(1, n_neuronas), 3)
        self.W = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, 
                          size=n_neuronas * n_neuronas_capa_anterior)
                          .reshape(n_neuronas_capa_anterior, n_neuronas), 3)

# ============================================================
# FUNCIÓN DE ENTRENAMIENTO
# ============================================================

def entrenamiento(epoch, X, Y, red_neuronal, lr=0.01):
    
    # ===== FORWARD PROPAGATION =====
    output = [X]
    
    for num_capa in range(len(red_neuronal)):
        z = output[-1] @ red_neuronal[num_capa].W + red_neuronal[num_capa].b
        a = red_neuronal[num_capa].funcion_act[0](z)
        output.append(a)
    
    # ===== BACKPROPAGATION =====
    back = list(range(len(output) - 1))
    back.reverse()
    
    delta = []
    
    for capa in back:
        a = output[capa + 1]
        
        if capa == back[0]:
            # Última capa (output)
            x = mse(a, Y)[1] * red_neuronal[capa].funcion_act[1](a)
            delta.append(x)
        else:
            # Capas ocultas
            x = delta[-1] @ W_temp * red_neuronal[capa].funcion_act[1](a)
            delta.append(x)
        
        W_temp = red_neuronal[capa].W.transpose()
        
        # ===== GRADIENT DESCENT =====
        red_neuronal[capa].b = red_neuronal[capa].b - np.mean(delta[-1], axis=0, keepdims=True) * lr
        red_neuronal[capa].W = red_neuronal[capa].W - output[capa].transpose() @ delta[-1] * lr
    
    return output[-1]

# ============================================================
# MAIN - CARGAR DATOS Y ENTRENAR
# ============================================================

print("=" * 60)
print("ENTRENAMIENTO DE RED NEURONAL")
print("Clasificación: CDMX vs Sydney")
print("=" * 60)

# 1. CARGAR DATOS
print("\n1. Cargando datos de entrenamiento...")
X = np.load('X_train.npy')
Y = np.load('Y_train.npy')

print(f"   ✓ X shape: {X.shape} (coordenadas GPS)")
print(f"   ✓ Y shape: {Y.shape} (etiquetas: 0=CDMX, 1=Sydney)")
print(f"   ✓ Total de ejemplos: {len(X)}")

# Mostrar algunos ejemplos
print("\n   Ejemplos de datos:")
print(f"   CDMX (Y=0):   lat={X[0][0]:.6f}, lon={X[0][1]:.6f}")
print(f"   Sydney (Y=1): lat={X[50][0]:.6f}, lon={X[50][1]:.6f}")

# 2. CREAR RED NEURONAL
print("\n2. Creando arquitectura de la red neuronal...")
neuronas = [2, 4, 8, 1]
funciones_activacion = [relu, relu, sigmoid]
red_neuronal = []

for paso in range(len(neuronas) - 1):
    nueva_capa = capa(neuronas[paso], neuronas[paso + 1], funciones_activacion[paso])
    red_neuronal.append(nueva_capa)

print(f"   ✓ Arquitectura: {neuronas}")
print(f"   ✓ Capas creadas: {len(red_neuronal)}")
print(f"   ✓ Funciones de activación: ReLU → ReLU → Sigmoid")

# 3. ENTRENAR LA RED
print("\n3. Entrenando la red neuronal...")
print("   (Esto puede tomar unos segundos...)")

EPOCHS = 500
LEARNING_RATE = 0.001

error_historico = []
predicciones_historico = []

for epoch in range(EPOCHS):
    # Entrenar
    prediccion = entrenamiento(epoch, X=X, Y=Y, red_neuronal=red_neuronal, lr=LEARNING_RATE)
    
    # Calcular error
    error_actual = mse(prediccion, Y)[0]
    error_historico.append(error_actual)
    predicciones_historico.append(prediccion)
    
    # Mostrar progreso cada 100 épocas
    if (epoch + 1) % 100 == 0:
        print(f"   Época {epoch + 1}/{EPOCHS} - Error: {error_actual:.6f}")

print(f"\n   ✓ Entrenamiento completado!")
print(f"   ✓ Error inicial: {error_historico[0]:.6f}")
print(f"   ✓ Error final: {error_historico[-1]:.6f}")
print(f"   ✓ Reducción del error: {(1 - error_historico[-1]/error_historico[0]) * 100:.2f}%")

# 4. EVALUAR RESULTADOS
print("\n" + "=" * 60)
print("RESULTADOS DEL ENTRENAMIENTO")
print("=" * 60)

predicciones_finales = predicciones_historico[-1]

# Predicciones para CDMX (primeras 50)
predicciones_cdmx = predicciones_finales[0:50]
# Predicciones para Sydney (últimas 50)
predicciones_sydney = predicciones_finales[50:100]

print("\nPredicciones para CDMX (debería estar cerca de 0):")
print(f"   Promedio: {np.mean(predicciones_cdmx):.6f}")
print(f"   Mínimo: {np.min(predicciones_cdmx):.6f}")
print(f"   Máximo: {np.max(predicciones_cdmx):.6f}")
print(f"   Primeras 5 predicciones: {predicciones_cdmx[:5].flatten()}")

print("\nPredicciones para Sydney (debería estar cerca de 1):")
print(f"   Promedio: {np.mean(predicciones_sydney):.6f}")
print(f"   Mínimo: {np.min(predicciones_sydney):.6f}")
print(f"   Máximo: {np.max(predicciones_sydney):.6f}")
print(f"   Primeras 5 predicciones: {predicciones_sydney[:5].flatten()}")

# Calcular precisión
umbral = 0.5
predicciones_binarias = (predicciones_finales > umbral).astype(int)
precision = np.mean(predicciones_binarias == Y) * 100

print(f"\n   ✓ Precisión del modelo: {precision:.2f}%")

# 5. MOSTRAR PESOS Y BIAS FINALES (PARA EL EXCEL)
print("\n" + "=" * 60)
print("PESOS Y BIAS FINALES (PARA VALIDAR EN EXCEL)")
print("=" * 60)

print("\n" + "-" * 60)
print("CAPA 1: Input (2) → Hidden 1 (4)")
print("-" * 60)
print("\nPesos W1 (2×4):")
print(red_neuronal[0].W)
print("\nBias b1 (1×4):")
print(red_neuronal[0].b)

print("\n" + "-" * 60)
print("CAPA 2: Hidden 1 (4) → Hidden 2 (8)")
print("-" * 60)
print("\nPesos W2 (4×8):")
print(red_neuronal[1].W)
print("\nBias b2 (1×8):")
print(red_neuronal[1].b)

print("\n" + "-" * 60)
print("CAPA 3: Hidden 2 (8) → Output (1)")
print("-" * 60)
print("\nPesos W3 (8×1):")
print(red_neuronal[2].W)
print("\nBias b3 (1×1):")
print(red_neuronal[2].b)

# 6. GUARDAR PESOS PARA USO POSTERIOR
print("\n" + "=" * 60)
print("GUARDANDO RESULTADOS")
print("=" * 60)

# Guardar pesos y bias
pesos_bias = {
    'W1': red_neuronal[0].W,
    'b1': red_neuronal[0].b,
    'W2': red_neuronal[1].W,
    'b2': red_neuronal[1].b,
    'W3': red_neuronal[2].W,
    'b3': red_neuronal[2].b
}

np.save('pesos_finales.npy', pesos_bias)
print("   ✓ Pesos guardados en: pesos_finales.npy")

# Guardar historial de error
np.save('error_historico.npy', error_historico)
print("   ✓ Error histórico guardado en: error_historico.npy")

# Guardar predicciones finales
np.save('predicciones_finales.npy', predicciones_finales)
print("   ✓ Predicciones guardadas en: predicciones_finales.npy")

# 7. GENERAR GRÁFICA DE ERROR
print("\n7. Generando gráfica del error...")

plt.figure(figsize=(10, 6))
plt.plot(range(EPOCHS), error_historico, linewidth=2, color='blue')
plt.xlabel('Época', fontsize=12)
plt.ylabel('Error (MSE)', fontsize=12)
plt.title('Evolución del Error Durante el Entrenamiento\nCDMX vs Sydney', fontsize=14)
plt.grid(True, alpha=0.3)
plt.savefig('error_entrenamiento.png', dpi=300, bbox_inches='tight')
print("   ✓ Gráfica guardada en: error_entrenamiento.png")

# 8. PRUEBA CON COORDENADAS ESPECÍFICAS
print("\n" + "=" * 60)
print("PRUEBA CON COORDENADAS ESPECÍFICAS")
print("=" * 60)

# Coordenadas de prueba
coordenadas_prueba = np.array([
    [19.421801, -99.134345],  # Centro CDMX
    [-33.878699, 151.193217]  # Centro Sydney
])

print("\nProbando con coordenadas centrales:")

for i, coords in enumerate(coordenadas_prueba):
    # Forward propagation manual
    output_test = [coords.reshape(1, 2)]
    
    for num_capa in range(len(red_neuronal)):
        z = output_test[-1] @ red_neuronal[num_capa].W + red_neuronal[num_capa].b
        a = red_neuronal[num_capa].funcion_act[0](z)
        output_test.append(a)
    
    prediccion = output_test[-1][0][0]
    ciudad = "CDMX" if i == 0 else "Sydney"
    
    print(f"\n{i+1}. {ciudad}:")
    print(f"   Coordenadas: lat={coords[0]:.6f}, lon={coords[1]:.6f}")
    print(f"   Predicción: {prediccion:.6f}")
    print(f"   Clasificación: {'CDMX' if prediccion < 0.5 else 'Sydney'}")

print("\n" + "=" * 60)
print("✓ ENTRENAMIENTO COMPLETADO")
print("=" * 60)
print("\nArchivos generados:")
print("  1. pesos_finales.npy - Pesos W y bias b de cada capa")
print("  2. error_historico.npy - Evolución del error")
print("  3. predicciones_finales.npy - Predicciones finales")
print("  4. error_entrenamiento.png - Gráfica del error")
print("\n¡Usa los pesos W y bias b mostrados arriba para validar en Excel!")
print("=" * 60)