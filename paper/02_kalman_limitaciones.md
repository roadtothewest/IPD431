# Limitaciones del Filtro de Kalman Bajo Ruido Extremo

## 2.1 El Filtro de Kalman (KF)

### Algoritmo

**Predicción:**
$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{A} \hat{\mathbf{x}}_{k-1|k-1}
$$
$$
\mathbf{P}_{k|k-1} = \mathbf{A} \mathbf{P}_{k-1|k-1} \mathbf{A}^\top + \mathbf{Q}
$$

**Actualización:**
$$
\mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{C}^\top (\mathbf{C} \mathbf{P}_{k|k-1} \mathbf{C}^\top + \mathbf{R})^{-1}
$$
$$
\hat{\mathbf{x}}_{k|k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}_k (\mathbf{y}_k - \mathbf{C} \hat{\mathbf{x}}_{k|k-1})
$$
$$
\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{C}) \mathbf{P}_{k|k-1}
$$

## 2.2 Sesgo Matemático en la Covarianza

### El Problema del Sesgo Conservador

Cuando el ruido real $\mathbf{R}_{\text{true}}$ excede al ruido modelado $\mathbf{R}_{\text{modelo}}$:

$$
\mathbf{R}_{\text{true}} \gg \mathbf{R}_{\text{modelo}}
$$

La innovación $\tilde{\mathbf{y}}_k = \mathbf{y}_k - \mathbf{C}\hat{\mathbf{x}}_{k|k-1}$ tiene covarianza:

$$
\mathbb{E}[\tilde{\mathbf{y}}_k \tilde{\mathbf{y}}_k^\top] = \mathbf{C}\mathbf{P}_{k|k-1}\mathbf{C}^\top + \mathbf{R}_{\text{true}}
$$

Pero el KF calcula $\mathbf{S}_k$ usando $\mathbf{R}_{\text{modelo}}$:

$$
\mathbf{S}_k = \mathbf{C}\mathbf{P}_{k|k-1}\mathbf{C}^\top + \mathbf{R}_{\text{modelo}} \ll \text{covarianza real}
$$

**Consecuencia**: La ganancia de Kalman $\mathbf{K}_k$ se vuelve demasiado pequeña, y el filtro **rechaza las mediciones** ("se vuelve conservador").

Para $C = [4, 1]$, la ganancia escalar es:

$$
K_k = \frac{P_{k|k-1} C^\top}{C P_{k|k-1} C^\top + R}
$$

Con $R$ subestimado, $K_k \to 0$ y el filtro ignora las observaciones.

### Divergencia por Ruido Cauchy

Si $\mathbf{v}_k \sim \text{Cauchy}(0, \gamma)$, la varianza es infinita. El KF asume:

$$
\mathbb{E}[\mathbf{v}_k \mathbf{v}_k^\top] = \mathbf{R}
$$

Pero Cauchy no tiene momentos de segundo orden → la matriz $\mathbf{S}_k$ es incorrecta → $\mathbf{K}_k$ óptimo no existe → divergencia.

## 2.3 Degradación en SNR Negativo

Para SNR $\leq 0$ dB (ruido $\geq$ señal):

- La innovación está dominada por ruido
- $\mathbf{K}_k$ depende de $\mathbf{P}_{k|k-1}$ que crece sin cota
- $\mathbf{P}_{k|k}$ no converge (oscila o diverge)
- RMSE $\to \infty$

Experimentalmente, para $C=[4,1]$:
- SNR = -15 dB: RMSE(KF) $\approx 1.57$
- SNR = +15 dB: RMSE(KF) $\approx 0.23$

## 2.4 Estrategias de Mitigación

### KF Robusto (Huber)
Reemplaza innovación lineal por función de Huber:

$$
\psi(d) = \begin{cases}
d & |d| \leq \delta \\
\delta \cdot \text{sign}(d) & |d| > \delta
\end{cases}
$$

### KF Adaptativo
Estima $\mathbf{R}$ en línea desde la ventana de innovaciones:

$$
\hat{\mathbf{R}}_k = \alpha \hat{\mathbf{R}}_{k-1} + (1-\alpha) \cdot \frac{1}{M} \sum_{i=k-M}^{k} \tilde{\mathbf{y}}_i \tilde{\mathbf{y}}_i^\top
$$

### Limitaciones de las Variantes Clásicas

| Método | Ventaja | Limitación |
|--------|---------|------------|
| KF Robusto | Outliers aislados | Degradado con ruido generalizado |
| KF Adaptativo | Sigue cambios lentos | Latencia en régimen transitorio |
| UKF/EKF | No-linealidad suave | No resuelve ruido extremo |

## 2.5 Referencias

- Huber, P. J. (1964). "Robust estimation of a location parameter". _The Annals of Mathematical Statistics_.
- Mehra, R. K. (1970). "On the identification of variances and adaptive Kalman filtering". _IEEE TAC_.
- Revach, G. et al. (2022). "KalmanNet: Neural Network Aided Kalman Filtering". _IEEE TSP_.
