import numpy as np
import pandas as pd

print("="*70)
print("COORDENADAS PARA PROBAR EN EXCEL")
print("="*70)

# Cargar datos
X = np.load('X_train.npy')
Y = np.load('Y_train.npy')

print(f"\nTotal de datos: {len(X)}")
print(f"- CDMX (Y=0): {np.sum(Y==0)} puntos")
print(f"- Sydney (Y=1): {np.sum(Y==1)} puntos")

# Separar por ciudad
cdmx_indices = np.where(Y == 0)[0]
sydney_indices = np.where(Y == 1)[0]

# Tomar 10 de cada una
cdmx_10 = X[cdmx_indices[:10]]
sydney_10 = X[sydney_indices[:10]]

print("\n" + "="*70)
print("10 COORDENADAS DE CIUDAD DE MÉXICO (CDMX)")
print("Etiqueta esperada: 0")
print("="*70)
print("\n{:<5} {:<15} {:<15}".format("No.", "Latitud", "Longitud"))
print("-"*70)

for i, coords in enumerate(cdmx_10, 1):
    print(f"{i:<5} {coords[0]:<15.6f} {coords[1]:<15.6f}")

print("\n" + "="*70)
print("10 COORDENADAS DE SYDNEY")
print("Etiqueta esperada: 1")
print("="*70)
print("\n{:<5} {:<15} {:<15}".format("No.", "Latitud", "Longitud"))
print("-"*70)

for i, coords in enumerate(sydney_10, 1):
    print(f"{i:<5} {coords[0]:<15.6f} {coords[1]:<15.6f}")

# Guardar en CSV para fácil copia
print("\n" + "="*70)
print("GUARDANDO EN CSV")
print("="*70)

# Crear DataFrame con los 20 puntos
df_cdmx = pd.DataFrame(cdmx_10, columns=['Latitud', 'Longitud'])
df_cdmx['Ciudad'] = 'CDMX'
df_cdmx['Etiqueta'] = 0

df_sydney = pd.DataFrame(sydney_10, columns=['Latitud', 'Longitud'])
df_sydney['Ciudad'] = 'Sydney'
df_sydney['Etiqueta'] = 1

df_prueba = pd.concat([df_cdmx, df_sydney], ignore_index=True)
df_prueba.to_csv('datos_prueba_excel.csv', index=False)

print("✓ Guardado en: datos_prueba_excel.csv")
print("\nPuedes abrir el CSV con Excel y copiar directamente las coordenadas")

# Crear versión con formato para copiar directo
print("\n" + "="*70)
print("FORMATO PARA COPIAR DIRECTO AL EXCEL (separado por TAB)")
print("="*70)
print("\nCDMX (copia estas líneas):")
print("Latitud\tLongitud")
for coords in cdmx_10:
    print(f"{coords[0]:.6f}\t{coords[1]:.6f}")

print("\nSydney (copia estas líneas):")
print("Latitud\tLongitud")
for coords in sydney_10:
    print(f"{coords[0]:.6f}\t{coords[1]:.6f}")

# Hacer predicciones con la red entrenada
print("\n" + "="*70)
print("PREDICCIONES DE LA RED PARA ESTOS 20 PUNTOS")
print("="*70)

# Cargar pesos
pesos = np.load('pesos_finales.npy', allow_pickle=True).item()

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return x * (x > 0)

def predecir(coords, pesos):
    """Forward propagation para una coordenada"""
    # Capa 1
    z1 = coords @ pesos['W1'] + pesos['b1']
    a1 = relu(z1)
    
    # Capa 2
    z2 = a1 @ pesos['W2'] + pesos['b2']
    a2 = relu(z2)
    
    # Capa 3
    z3 = a2 @ pesos['W3'] + pesos['b3']
    a3 = sigmoid(z3)
    
    return a3[0][0]

print("\nCDMX - Predicciones (debería ser cercano a 0):")
print("{:<5} {:<15} {:<15} {:<15} {:<15}".format("No.", "Latitud", "Longitud", "Predicción", "Clase"))
print("-"*80)

for i, coords in enumerate(cdmx_10, 1):
    pred = predecir(coords.reshape(1, 2), pesos)
    clase = "CDMX" if pred < 0.5 else "Sydney"
    print(f"{i:<5} {coords[0]:<15.6f} {coords[1]:<15.6f} {pred:<15.10f} {clase:<15}")

print("\nSydney - Predicciones (debería ser cercano a 1):")
print("{:<5} {:<15} {:<15} {:<15} {:<15}".format("No.", "Latitud", "Longitud", "Predicción", "Clase"))
print("-"*80)

for i, coords in enumerate(sydney_10, 1):
    pred = predecir(coords.reshape(1, 2), pesos)
    clase = "CDMX" if pred < 0.5 else "Sydney"
    print(f"{i:<5} {coords[0]:<15.6f} {coords[1]:<15.6f} {pred:<15.10f} {clase:<15}")

print("\n" + "="*70)
print("✓ LISTO PARA USAR EN EXCEL")
print("="*70)
print("\nTips para el Excel:")
print("1. Copia las coordenadas una por una al input del Excel")
print("2. Verifica que el output del Excel coincida con la predicción de arriba")
print("3. Si difieren, revisa que W y b estén copiados correctamente")