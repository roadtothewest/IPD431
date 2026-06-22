# Matriz Comparativa de Arquitecturas

## Tabla Principal

| # | Modelo | Categoría | Arq. Base | #Params | Tamaño FP32 | Tamaño Cuant. INT8 | Ruido | Requiere Ground-Truth | Adaptativo | Código Disp. |
|---|--------|-----------|-----------|---------|-------------|-------------------|-------|----------------------|------------|-------------|
| 1 | **KalmanNet** | Híbrido | GRU | 2,067 | 8.1 KB | 2.1 KB | Cualquiera | Sí | ✗ | [GitHub](https://github.com/KalmanNet) |
| 2 | **Recursive KNet** | Híbrido | GRU+Joseph | 3,124 | 12.2 KB | 3.1 KB | No-Gauss | Sí | ✗ | [GitHub](https://github.com/ixblue/RecursiveKalmanNet) |
| 3 | **Adaptive KNet** | Híbrido | GRU+Hyper | 2,890 | 11.3 KB | 2.9 KB | Cualquiera | Sí | ✓ | arXiv |
| 4 | **Split-KNet** | Híbrido | 2×RNN | 4,008 | 15.7 KB | 3.9 KB | Cualquiera | Sí | ✗ | [GitHub](https://github.com/geonchoi/Split-KalmanNet) |
| 5 | **GSP-KNet** | Híbrido | GRU+GSP | ~30K | ~120 KB | ~30 KB | Cualquiera | Sí | ✗ | [GitHub](https://github.com/NimrodLeinwand/GSP-KalmanNet) |
| 6 | **Deep KF** | E2E | VAE+RNN | ~100K | ~400 KB | ~100 KB | Gauss | Sí | ✗ | [GitHub](https://github.com/kokikwbt/deep-kalman-filter) |
| 7 | **Model-Free NF** | E2E | Mamba-2 | 85K | 340 KB | 85 KB | Cualquiera | Sí | ✗ | arXiv |
| 8 | **Bussgang KNet** | Híbrido | GRU | ~2.5K | ~10 KB | ~2.5 KB | No-Gauss/1bit | Sí | ✗ | arXiv |
| 9 | **Diff. KF** | Híbrido | KF+adjoint | Variable | Variable | Variable | Gauss | Sí | ✗ | arXiv |
| 10 | **Unsup. KNet** | Híbrido | GRU | ~2K | ~8 KB | ~2 KB | Cualquiera | **No** | ✓ | arXiv |

## Candidatos para Implementación (< 2 MB)

| Candidato | Prioridad | Razón |
|-----------|-----------|-------|
| **KalmanNet** | 🔴 Alta | Ya implementado en `src/kalmannet.py`. Requiere entrenamiento completo (50 épocas, batch 64, ~30 min en GPU). |
| **Two-Stage (CNN+KF)** | 🔴 Alta | Ya implementado en `src/tsi.py`. Arquitectura más liviana (< 8 KB). Sin recurrencia, ideal para MCUs. |
| **Adaptive KNet** | 🟡 Media | Extensión natural de KalmanNet. Útil si probamos cambios abruptos de SNR. |
| **Bussgang KNet** | 🟢 Baja | Solo relevante si exploramos cuantización 1-bit en sensores. |

## Complejidad Computacional

| Modelo | MACs/frame (estimado) | Throughput relativo | Latencia (T=200) |
|--------|----------------------|---------------------|-------------------|
| KF clásico | ~50 | 1.0× (baseline) | ~0.04 ms |
| KF Robusto | ~60 | 0.8× | ~0.05 ms |
| KF Adaptativo | ~200 | 0.3× | ~0.12 ms |
| **KalmanNet** | ~2K | 0.1× | ~0.4 ms |
| **TSI (CNN+KF)** | ~5K | 0.05× | ~0.8 ms |
| Transformer | ~100K | 0.002× | ~20 ms |
| Mamba-2 | ~10K | 0.02× | ~2 ms |

## Decisión de Arquitecturas para el Proyecto

Basado en la tabla, proponemos las siguientes arquitecturas:

### Línea Base (Clásicos)
1. **KF estándar** — óptimo Gaussiano, baseline inferior
2. **KF Robusto (Huber)** — robusto a outliers aislados
3. **KF Adaptativo** — estimación en línea de R

### Propuestos (Neuronales)
1. **KalmanNet** (GRU, ~8 KB) — representante híbrido por excelencia
2. **Two-Stage CNN + KF** (< 8 KB) — nuestra propuesta, desplegable en MCU
3. *(Opcional)* **Mamba-2** (~340 KB) — si el presupuesto de parámetros lo permite

### Criterio de Selección
- **Precisión**: RMSE vs SNR medida en 20+ trials
- **Tamaño**: < 2 MB en disco (FP32) para desplegabilidad en microcontroladores
- **Throughput**: > 1000 frames/segundo en CPU
- **Robustez**: degradación suave bajo Cauchy y ruido contaminado
