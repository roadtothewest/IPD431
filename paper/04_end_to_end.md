# Categoría 2: Estimadores Neuronales End-to-End (Data-Driven Puros)

## Paper 6 — Deep Kalman Filters (DKF)

| Campo | Valor |
|-------|-------|
| **Autores** | R. G. Krishnan, U. Shalit, D. Sontag |
| **Publicación** | arXiv, 2015 |
| **arXiv** | [1511.05121](https://arxiv.org/abs/1511.05121) |
| **Arquitectura** | VAE + RNN (transiciones no lineales) |
| **# Parámetros** | ~100,000+ |
| **Tamaño FP32** | ~400 KB+ |
| **Aplicable a <2 MB** | ✅ Sí (con cuantización) |

### Resumen
Utiliza Autoencoders Variacionales (VAEs) e Inferencia Bayesiana Variacional para modelar transiciones de estado latentes altamente ruidosas. Introduce el algoritmo unificado para aprender una amplia gama de filtros de Kalman usando optimización variacional.

### Aporte Clave para el Paper
Sus ecuaciones de verosimilitud (log-likelihood) en el espacio latente servirán como **baseline teórico** del estado del arte temprano. Es el primer trabajo que conecta KF con deep generative models.

---

## Paper 7 — Model-Free Neural Filtering

| Campo | Valor |
|-------|-------|
| **Autores** | Z. Liu, H. Walker, R. Jain |
| **Publicación** | arXiv, 2026 |
| **arXiv** | [2601.21266](https://arxiv.org/abs/2601.21266) |
| **Arquitectura** | Mamba, Mamba-2, GRU, LSTM, Transformer |
| **# Parámetros** | ~85K (Mamba-2 mínimo) |
| **Tamaño FP32** | ~340 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Comparación sistemática de filtros clásicos (PF, UKF, EKF) vs modelos neuronales (SSMs, RNNs, Transformers) en sistemas no lineales. Conclusión principal: los SSMs (Mamba/Mamba-2) son los más fuertes entre los estimadores neuronales, acercándose a filtros clásicos sin acceso a ecuaciones del sistema.

### Aporte Clave para el Paper
**Guía maestra** para saber qué métricas tabulares exigirle a nuestro entregable (RMSE vs SNR, MACs, throughput). Proporciona tabla NRMSE cruzada para 10 métodos.

---

## Paper 8 — Bussgang-Aided KalmanNet (BKNet)

| Campo | Valor |
|-------|-------|
| **Autores** | C. Jung, T. Ha, H. Kim, J. Park |
| **Publicación** | Sometido a IEEE TVT, 2025 |
| **arXiv** | [2507.17284](https://arxiv.org/abs/2507.17284) |
| **Arquitectura** | GRU + descomposición Bussgang + dithering |
| **# Parámetros** | ~2,500 |
| **Tamaño FP32** | ~10 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Estudia el colapso de observabilidad bajo cuantización extrema (1-bit). Combina el teorema de Bussgang (linealización de no-linealidades) con KalmanNet para filtrar bajo observaciones binarias severamente degradadas.

### Aporte Clave para el Paper
Matemáticamente útil para entender el **fracaso de los filtros cuando las lecturas se saturan** debido a alta amplitud de ruido. Concepto de dithering como pre-procesamiento.

---

## Paper 9 — Differentiable Kalman Filter (DKF)

| Campo | Valor |
|-------|-------|
| **Autores** | Y. Wu, S. He |
| **Publicación** | arXiv, 2025 |
| **arXiv** | [2509.07474](https://arxiv.org/abs/2509.07474) |
| **Arquitectura** | KF diferenciable + adjoint optimization |
| **# Parámetros** | Variable (según modelo de corrección) |
| **Tamaño FP32** | Variable |
| **Aplicable a <2 MB** | Depende de la implementación |

### Resumen
Incrusta matrices físicas como pesos diferenciables dentro del grafo computacional de PyTorch. Marco de optimización de dos niveles (field inversion + closure model) para reducir el desajuste entre dinámica aproximada y verdadera.

### Aporte Clave para el Paper
Su método de **backpropagation a través de inversos de matrices** facilitará programar nuestra línea base híbrida. Demuestra reducción del 90%+ en error vs KF clásico.

---

## Paper 10 — Unsupervised Learned Kalman Filtering

| Campo | Valor |
|-------|-------|
| **Autores** | G. Revach, N. Shlezinger, T. Locher, X. Ni, R. van Sloun, Y. C. Eldar |
| **Publicación** | EUSIPCO 2022 |
| **arXiv** | [2110.09005](https://arxiv.org/abs/2110.09005) |
| **Arquitectura** | GRU (KalmanNet sin ground-truth) |
| **# Parámetros** | ~2,000 |
| **Tamaño FP32** | ~8 KB |
| **Aplicable a <2 MB** | ✅ Sí |

### Resumen
Adapta KalmanNet para aprender en modo no supervisado: sin requerir estados ground-truth. Usa la predicción interna de la siguiente observación como pérdida. Permite adaptación en línea a cambios en el modelo SS.

### Aporte Clave para el Paper
Posibilidad de replicar este **loss no supervisado** si simulamos entornos donde solo contamos con la salida $\mathbf{y}_k$ extremadamente corrompida. Ideal para escenarios reales sin ground-truth.

---

## Tabla Resumen — Categoría 2

| # | Modelo | Arq. Base | #Params | Tamaño | Ruido | Sup. |
|---|--------|-----------|---------|--------|-------|------|
| 6 | Deep KF | VAE+RNN | ~100K | 400 KB | Gauss | Sí |
| 7 | Model-Free NF | Mamba-2 | ~85K | 340 KB | Cualquiera | Sí |
| 8 | Bussgang KNet | GRU | ~2.5K | 10 KB | No-Gauss | Sí |
| 9 | Differentiable KF | KF+adjoint | Variable | Variable | Gauss | No |
| 10 | Unsup. KNet | GRU | ~2K | 8 KB | Cualquiera | **No** |
