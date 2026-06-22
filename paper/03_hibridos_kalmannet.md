# Categoría 1: Filtros de Kalman Aumentados por Deep Learning (Híbridos)

## Paper 1 — KalmanNet

| Campo | Valor |
|-------|-------|
| **Autores** | G. Revach, N. Shlezinger, X. Ni, A. López Escoriza, R. J. G. van Sloun, Y. C. Eldar |
| **Publicación** | IEEE Transactions on Signal Processing, Vol. 70, 2022 |
| **arXiv** | [2107.10043](https://arxiv.org/abs/2107.10043) |
| **Arquitectura** | GRU (hidden=32, 2 capas) + flujo KF |
| **# Parámetros** | ~2,000 |
| **Tamaño FP32** | ~8 KB |
| **Tamaño cuantizado** | ~2 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
KalmanNet reemplaza el cálculo analítico de la ganancia de Kalman por una red GRU que aprende el mapeo desde innovaciones y estados predichos hacia la ganancia óptima. Mantiene la estructura predictiva/correctiva del KF pero sin requerir conocimiento de $\mathbf{Q}$, $\mathbf{R}$, ni linealidad del sistema.

### Aporte Clave para el Paper
Es la arquitectura **fundacional** del concepto híbrido. Su función de pérdida (MSE entre estados estimados y reales) y su métrica de convergencia son el baseline contra el que compararemos nuestras implementaciones.

---

## Paper 2 — Recursive KalmanNet (RKN)

| Campo | Valor |
|-------|-------|
| **Autores** | H. Mortada, C. Falcon, Y. Kahil, M. Clavaud, J.-P. Michel |
| **Publicación** | EUSIPCO 2025 |
| **arXiv** | [2506.11639](https://arxiv.org/abs/2506.11639) |
| **Arquitectura** | GRU + fórmula recursiva de Joseph |
| **# Parámetros** | ~3,000 |
| **Tamaño FP32** | ~12 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Extiende KalmanNet propagando la covarianza del error mediante la fórmula de Joseph recursiva y optimizando la log-verosimilitud Gaussiana negativa. Crítico para cuantificación de incertidumbre estadística consistente.

### Aporte Clave para el Paper
Demuestra que la red puede ofrecer **cuantificación real de incertidumbre** bajo ruido no Gaussiano. Relevante para la sección de probabilidad del proyecto.

---

## Paper 3 — Adaptive KalmanNet (AKNet)

| Campo | Valor |
|-------|-------|
| **Autores** | X. Ni, G. Revach, N. Shlezinger |
| **Publicación** | ICASSP 2024 |
| **arXiv** | [2309.07016](https://arxiv.org/abs/2309.07016) |
| **Arquitectura** | GRU + hypernetwork (LoRA-style) |
| **# Parámetros** | ~3,000 |
| **Tamaño FP32** | ~12 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
AKNet usa una hypernetwork compacta para generar pesos de modulación dependientes del contexto, permitiendo adaptación rápida a cambios en el modelo SS sin reentrenamiento.

### Aporte Clave para el Paper
Potencial uso si testeamos la topología lineal con perturbaciones escalón durante la simulación. Mecanismo de adaptación en tiempo real.

---

## Paper 4 — Split-KalmanNet

| Campo | Valor |
|-------|-------|
| **Autores** | G. Choi, J. Park, N. Shlezinger, Y. C. Eldar, N. Lee |
| **Publicación** | IEEE Transactions on Vehicular Technology, 2023 |
| **arXiv** | [2210.09636](https://arxiv.org/abs/2210.09636) |
| **Arquitectura** | 2 RNNs paralelas (covarianza estado + innovación) |
| **# Parámetros** | ~4,000 |
| **Tamaño FP32** | ~16 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Divide el cómputo de la ganancia en dos RNNs independientes: una para la covarianza del estado a priori y otra para la innovación. Esto desacopla los efectos de desajuste en modelo de estado y observación.

### Aporte Clave para el Paper
Referencia literaria directa para argumentar nuestro enfoque de **Two Stage Inference (TSI)**, donde una etapa preliminar lidia con los outliers antes de la corrección del estado.

---

## Paper 5 — GSP-KalmanNet

| Campo | Valor |
|-------|-------|
| **Autores** | I. Buchnik, G. Sagi, N. Leinwand, Y. Loya, N. Shlezinger, T. Routtenberg |
| **Publicación** | Sometido a IEEE (2023) |
| **arXiv** | [2311.16602](https://arxiv.org/abs/2311.16602) |
| **Arquitectura** | GRU + filtrado en dominio espectral de grafos |
| **# Parámetros** | Variable (depende del grafo) |
| **Tamaño FP32** | ~30–100 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Extiende KalmanNet al dominio de señales en grafos, filtrando en el dominio de frecuencias del grafo (GFT) para simplificar la complejidad computacional.

### Aporte Clave para el Paper
Ideas para procesar convoluciones 1D de la señal ruidosa como pre-filtro de características. La noción de filtrado espectral es análoga a nuestra CNN 1D en TSI.

---

## Tabla Resumen — Categoría 1

| # | Modelo | Arq. Base | #Params | Tamaño | Ruido | Adap. |
|---|--------|-----------|---------|--------|-------|-------|
| 1 | KalmanNet | GRU | ~2K | 8 KB | Cualquiera | ✗ |
| 2 | Recursive KNet | GRU+Joseph | ~3K | 12 KB | No-Gauss | ✗ |
| 3 | Adaptive KNet | GRU+Hyper | ~3K | 12 KB | Cualquiera | ✓ |
| 4 | Split-KNet | 2×RNN | ~4K | 16 KB | Cualquiera | ✗ |
| 5 | GSP-KNet | GRU+GSP | ~30K | 120 KB | Cualquiera | ✗ |
