# Formulación del Problema de Estimación de Estado

## 1.1 Modelo de Espacio de Estados (SSM)

Consideramos un sistema dinámico lineal en tiempo discreto descrito por:

$$
\mathbf{x}_{k+1} = \mathbf{A} \mathbf{x}_k + \mathbf{w}_k, \quad
\mathbf{w}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{Q})
$$

$$
\mathbf{y}_k = \mathbf{C} \mathbf{x}_k + \mathbf{v}_k, \quad
\mathbf{v}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{R})
$$

donde:
- $\mathbf{x}_k \in \mathbb{R}^{2}$ es el vector de estado oculto (posición, velocidad)
- $\mathbf{y}_k \in \mathbb{R}^{1}$ es la observación ruidosa
- $\mathbf{w}_k$ y $\mathbf{v}_k$ son ruidos blancos Gaussianos independientes

### Planta de Juguete (Toy Plant)

Para este estudio utilizamos la siguiente configuración:

$$
\mathbf{A} = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \quad
\mathbf{C} = \begin{bmatrix} 4 & 1 \end{bmatrix}, \quad
\Delta t = 1.0
$$

**Propiedades de la planta:**
- **Matriz C asimétrica**: el acoplamiento $[4, 1]$ pondera fuertemente la posición sobre la velocidad en la observación, lo que dificulta la estimación de velocidad en regímenes de bajo SNR.
- **Sistema mal condicionado**: la relación de aspecto entre los estados (posición ~10–100, velocidad ~1–10) frente a una observación 1D crea un cuello de botella informacional.

## 1.2 Relación Señal-Ruido (SNR)

Definimos SNR como:

$$
\text{SNR}_{\text{dB}} = 10 \log_{10}\left(\frac{\sigma^2_{\text{señal}}}{\sigma^2_{\text{ruido}}}\right)
$$

Para nuestros experimentos, barremos SNR desde +15 dB hasta -15 dB fijando:

$$
\mathbf{Q} = \begin{bmatrix} 0.1 & 0 \\ 0 & 0.05 \end{bmatrix}, \quad
\mathbf{R} = \frac{1}{\text{SNR}} \cdot \mathbf{I}
$$

## 1.3 Modos de Ruido

### Gaussiano Puro
Ruido blanco Gaussiano en ambos procesos:

$$
\mathbf{w}_k \sim \mathcal{N}(0, \mathbf{Q}), \quad
\mathbf{v}_k \sim \mathcal{N}(0, \mathbf{R})
$$

El KF es óptimo en MMSE bajo este escenario.

### Ruido Contaminado (Non-Gaussian)
Con probabilidad $\epsilon$ el ruido de medición se multiplica por $\kappa$:

$$
\mathbf{v}_k \sim \begin{cases}
\mathcal{N}(0, \mathbf{R}) & \text{con prob. } 1-\epsilon \\
\mathcal{N}(0, \kappa \mathbf{R}) & \text{con prob. } \epsilon
\end{cases}
$$

Parámetros típicos: $\epsilon = 0.12$, $\kappa = 50$. Simula outliers de sensores reales.

### Ruido Cauchy (Varianza Infinita)
$$
\mathbf{v}_k \sim \text{Cauchy}(0, \gamma)
$$

El KF asume varianza finita → divergencia matemática garantizada.

### Perturbación Escalón
En $k = t_{\text{step}}$, se aplica un salto $\Delta$ al estado:

$$
\mathbf{x}_{t_{\text{step}},0} \mathrel{+}= \Delta
$$

Simula fallos bruscos del sistema (ej. colisión, frenado abrupto).

## 1.4 Problema de Estimación

Dado $\mathbf{y}_{1:T}$, estimar $\mathbf{x}_k$ en tiempo real minimizando:

$$
\hat{\mathbf{x}}_k = \arg\min_{\hat{\mathbf{x}}} \mathbb{E}\left[ \|\mathbf{x}_k - \hat{\mathbf{x}}\|^2 \mid \mathbf{y}_{1:k} \right]
$$

**Métrica principal**: RMSE (Root Mean Squared Error)

$$
\text{RMSE} = \sqrt{\frac{1}{T} \sum_{k=1}^T \|\mathbf{x}_k - \hat{\mathbf{x}}_k\|^2}
$$

## 1.5 Referencias

- Kalman, R. E. (1960). "A new approach to linear filtering and prediction problems". _Journal of Basic Engineering_.
- Anderson, B. D. O. & Moore, J. B. (1979). _Optimal Filtering_. Prentice-Hall.
