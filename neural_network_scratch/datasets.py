import pandas as pd 
import numpy as np 

def generar_coordenadas_ciudad(lat_centro, lon_centro, num_puntos=150, dispersion=50):
    """
    Genera puntos GPS alrededor de una coordenada central.
    
    Parámetros:
    - lat_centro: Latitud del centro de la ciudad
    - lon_centro: Longitud del centro de la ciudad
    - num_puntos: Cantidad de puntos a generar (default: 150)
    - dispersion: Factor de dispersión (mayor = más dispersos, default: 50)
    
    Retorna:
    - DataFrame con columnas [lat, lon]
    """
    # Generar puntos aleatorios con distribución normal
    puntos_aleatorios = np.random.randn(num_puntos, 2)
    
    # Ajustar dispersión y centrar en las coordenadas
    puntos_ciudad = puntos_aleatorios / [dispersion, dispersion] + [lat_centro, lon_centro]
    
    # Redondear a 6 decimales (precisión GPS estándar)
    puntos_ciudad = np.round(puntos_ciudad, 6)
    
    # Crear DataFrame
    df = pd.DataFrame(puntos_ciudad, columns=['lat', 'lon'])
    
    return df


# ========================================
# GENERAR DATOS PARA AMBAS CIUDADES
# ========================================

# Coordenadas centrales
CDMX_centro = [19.421801, -99.134345]
Sydney_centro = [-33.878699, 151.193217]

# Número de puntos por ciudad
N = 50

print("="*60)
print("GENERANDO DATASET DE COORDENADAS GPS")
print("="*60)

# Generar puntos para Ciudad de México
print(f"\n1. Generando {N} puntos para Ciudad de México...")
datos_cdmx = generar_coordenadas_ciudad(
    lat_centro=CDMX_centro[0], 
    lon_centro=CDMX_centro[1], 
    num_puntos=N,
    dispersion=50  # Ajusta este valor para más/menos dispersión
)
print(f"   ✓ {len(datos_cdmx)} puntos generados")
print(f"   Centro: {CDMX_centro}")
print("\n   Primeros 5 puntos:")
print(datos_cdmx.head())

# Generar puntos para Sydney
print(f"\n2. Generando {N} puntos para Sydney, Australia...")
datos_sydney = generar_coordenadas_ciudad(
    lat_centro=Sydney_centro[0], 
    lon_centro=Sydney_centro[1], 
    num_puntos=N,
    dispersion=50
)
print(f"   ✓ {len(datos_sydney)} puntos generados")
print(f"   Centro: {Sydney_centro}")
print("\n   Primeros 5 puntos:")
print(datos_sydney.head())

# ========================================
# COMBINAR DATOS Y CREAR ETIQUETAS
# ========================================

print("\n3. Combinando datos y creando etiquetas...")

# Combinar los DataFrames
X = pd.concat([datos_cdmx, datos_sydney], ignore_index=True)

# Crear etiquetas: 0 = CDMX, 1 = Sydney
y = [0] * N + [1] * N
X['ciudad'] = y
X['nombre_ciudad'] = ['CDMX']*N + ['Sydney']*N

print(f"   ✓ Dataset completo: {len(X)} puntos")
print(f"   - CDMX (etiqueta 0): {N} puntos")
print(f"   - Sydney (etiqueta 1): {N} puntos")

# ========================================
# PREPARAR DATOS PARA LA RED NEURONAL
# ========================================

print("\n4. Preparando datos para entrenamiento...")

# Extraer X (coordenadas) y Y (etiquetas) en formato numpy
X_train = X[['lat', 'lon']].values
Y_train = np.array(y).reshape(len(y), 1)

print(f"   ✓ X_train shape: {X_train.shape}")
print(f"   ✓ Y_train shape: {Y_train.shape}")

# ========================================
# GUARDAR DATOS
# ========================================

print("\n5. Guardando datos en archivos...")

# Guardar en CSV
X.to_csv('dataset_ciudades.csv', index=False)
print("   ✓ Guardado: dataset_ciudades.csv")

# Guardar X e Y por separado para la red neuronal
np.save('X_train.npy', X_train)
np.save('Y_train.npy', Y_train)
print("   ✓ Guardado: X_train.npy")
print("   ✓ Guardado: Y_train.npy")

# ========================================
# MOSTRAR RESUMEN Y ESTADÍSTICAS
# ========================================

print("\n" + "="*60)
print("RESUMEN DEL DATASET")
print("="*60)

print(f"\nTotal de puntos: {len(X)}")
print(f"\nCiudad de México (CDMX):")
print(f"  - Centro: ({CDMX_centro[0]}, {CDMX_centro[1]})")
print(f"  - Puntos generados: {N}")
print(f"  - Rango latitud: [{datos_cdmx['lat'].min():.6f}, {datos_cdmx['lat'].max():.6f}]")
print(f"  - Rango longitud: [{datos_cdmx['lon'].min():.6f}, {datos_cdmx['lon'].max():.6f}]")

print(f"\nSydney:")
print(f"  - Centro: ({Sydney_centro[0]}, {Sydney_centro[1]})")
print(f"  - Puntos generados: {N}")
print(f"  - Rango latitud: [{datos_sydney['lat'].min():.6f}, {datos_sydney['lat'].max():.6f}]")
print(f"  - Rango longitud: [{datos_sydney['lon'].min():.6f}, {datos_sydney['lon'].max():.6f}]")

print("\n" + "="*60)
print("MUESTRA DEL DATASET COMBINADO")
print("="*60)
print("\nPrimeros 5 puntos de CDMX:")
print(X.head(5))
print("\nPrimeros 5 puntos de Sydney:")
print(X.iloc[N:N+5])

print("\n" + "="*60)
print("✓ DATASET LISTO PARA ENTRENAR")
print("="*60)
print("\nPara usar en tu red neuronal:")
print("  X_train = np.load('X_train.npy')")
print("  Y_train = np.load('Y_train.npy')")