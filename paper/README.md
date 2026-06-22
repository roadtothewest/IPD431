# Marco Teórico y Estado del Arte — IPD431

> **Proyecto**: Estimación Robusta de Estado: Filtros de Kalman vs Redes Neuronales
> **Curso**: IPD431 — Probabilidad y Procesos (Magíster)
> **Objetivo**: Paper de 8–10 páginas

## Checklist Metodológico

- [x] **Repositorio base** con código funcional (KF, KF Robusto, KF Adaptativo, KalmanNet, TSI)
- [x] **Figuras generadas** (16 archivos en `figs/`)
- [x] **Datos de experimentos** (`data/resultados_grid.json`)
- [x] **Documentación del marco teórico** (`paper/01` a `paper/05`)
- [x] **Notebooks Jupyter** (`notebooks/01`, `02`, `03`)

### Pendiente (Fase 2)

- [ ] **Descarga de PDFs** de los 10 papers (ver tabla abajo)
- [ ] **Entrenamiento completo** de KalmanNet (50 épocas, batch 64)
- [ ] **Entrenamiento completo** de TSI (30 épocas, batch 32)
- [ ] **Métrica de tamaño de modelo** (verificar <2 MB)
- [ ] **Redacción del paper** (8–10 páginas, formato IEEE o similar)

## Enlaces a los 10 Papers

### Categoría 1: Híbridos Kalman + Deep Learning

| # | Paper | arXiv | Código | PDF |
|---|-------|-------|--------|-----|
| 1 | KalmanNet (Revach et al., 2022) | [2107.10043](https://arxiv.org/abs/2107.10043) | [GitHub](https://github.com/KalmanNet) | [PDF](https://arxiv.org/pdf/2107.10043) |
| 2 | Recursive KalmanNet (Mortada et al., 2025) | [2506.11639](https://arxiv.org/abs/2506.11639) | [GitHub](https://github.com/ixblue/RecursiveKalmanNet) | [PDF](https://arxiv.org/pdf/2506.11639) |
| 3 | Adaptive KalmanNet (Ni et al., 2024) | [2309.07016](https://arxiv.org/abs/2309.07016) | — | [PDF](https://arxiv.org/pdf/2309.07016) |
| 4 | Split-KalmanNet (Choi et al., 2023) | [2210.09636](https://arxiv.org/abs/2210.09636) | [GitHub](https://github.com/geonchoi/Split-KalmanNet) | [PDF](https://arxiv.org/pdf/2210.09636) |
| 5 | GSP-KalmanNet (Buchnik et al., 2023) | [2311.16602](https://arxiv.org/abs/2311.16602) | [GitHub](https://github.com/NimrodLeinwand/GSP-KalmanNet) | [PDF](https://arxiv.org/pdf/2311.16602) |

### Categoría 2: End-to-End

| # | Paper | arXiv | Código | PDF |
|---|-------|-------|--------|-----|
| 6 | Deep Kalman Filters (Krishnan et al., 2015) | [1511.05121](https://arxiv.org/abs/1511.05121) | [GitHub](https://github.com/kokikwbt/deep-kalman-filter) | [PDF](https://arxiv.org/pdf/1511.05121) |
| 7 | Model-Free Neural Filtering (Liu et al., 2026) | [2601.21266](https://arxiv.org/abs/2601.21266) | — | [PDF](https://arxiv.org/pdf/2601.21266) |
| 8 | Bussgang-Aided KNet (Jung et al., 2025) | [2507.17284](https://arxiv.org/abs/2507.17284) | — | [PDF](https://arxiv.org/pdf/2507.17284) |
| 9 | Differentiable KF (Wu & He, 2025) | [2509.07474](https://arxiv.org/abs/2509.07474) | — | [PDF](https://arxiv.org/pdf/2509.07474) |
| 10 | Unsupervised Learned KF (Revach et al., 2022) | [2110.09005](https://arxiv.org/abs/2110.09005) | — | [PDF](https://arxiv.org/pdf/2110.09005) |

## Estructura del Repositorio

```
IPD431/
├── paper/                          # Documentación del marco teórico
│   ├── README.md                   # ← Este archivo (checklist + enlaces)
│   ├── 01_problema_formulacion.md  # Formulación del problema
│   ├── 02_kalman_limitaciones.md   # Limitaciones del KF
│   ├── 03_hibridos_kalmannet.md    # Papers híbridos (Cat. 1)
│   ├── 04_end_to_end.md            # Papers end-to-end (Cat. 2)
│   └── 05_tabla_comparativa.md     # Matriz comparativa
├── notebooks/                      # Jupyter notebooks
│   ├── 01_divergencia_kf.ipynb     # Simulación de falla base
│   ├── 02_comparativa_filtros.ipynb# KF vs Robustos vs Adaptativo
│   └── 03_kalmannet_y_tsi.ipynb    # KalmanNet y TSI
├── src/                            # Código fuente
│   ├── planta.py                   # Planta lineal C=[4,1]
│   ├── kalman_filter.py            # KF, Robusto, Adaptativo
│   ├── kalmannet.py                # KalmanNet (GRU)
│   ├── tsi.py                      # Two-Stage Inference (CNN+KF)
│   ├── simulacion.py               # Simulaciones y gráficos
│   └── experimentos.py             # Grid de experimentos
├── figs/                           # Figuras generadas (16)
├── data/                           # Datos de resultados
├── requirements.txt                # Dependencias
└── .gitignore
```

## Próximos Pasos (Mañana)

1. Decidir 2–3 arquitecturas para implementación final
2. Entrenar modelos con hiperparámetros óptimos
3. Generar tabla comparativa RMSE + tamaño + throughput
4. Redactar paper de 8–10 páginas
