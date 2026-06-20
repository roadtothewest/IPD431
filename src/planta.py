import numpy as np
from dataclasses import dataclass, field

@dataclass
class PlantaLineal:
    dt: float = 1.0
    dim_x: int = 2
    dim_y: int = 1

    A: np.ndarray = field(init=False)
    C: np.ndarray = field(init=False)

    def __post_init__(self):
        self.A = np.array([[1.0, self.dt],
                           [0.0, 1.0]])
        self.C = np.array([[4.0, 1.0]])

    def generar_trayectoria(self, T: int, Q: np.ndarray, R: np.ndarray,
                            x0: np.ndarray | None = None) -> tuple:
        dim_x = self.dim_x
        xs = np.zeros((T, dim_x))
        ys = np.zeros((T, self.dim_y))

        if x0 is None:
            x0 = np.zeros(dim_x)
        x = x0.copy()

        for k in range(T):
            w = np.random.multivariate_normal(np.zeros(dim_x), Q)
            x = self.A @ x + w
            v = np.random.multivariate_normal(np.zeros(self.dim_y), R)
            y = self.C @ x + v
            xs[k] = x
            ys[k] = y.flatten()

        return xs, ys

    def generar_trayectoria_contaminada(self, T: int, Q: np.ndarray, R_base: np.ndarray,
                                         epsilon: float = 0.1, kappa: float = 20.0,
                                         x0: np.ndarray | None = None) -> tuple:
        dim_x = self.dim_x
        xs = np.zeros((T, dim_x))
        ys = np.zeros((T, self.dim_y))

        if x0 is None:
            x0 = np.zeros(dim_x)
        x = x0.copy()

        for k in range(T):
            w = np.random.multivariate_normal(np.zeros(dim_x), Q)
            x = self.A @ x + w

            if np.random.rand() < epsilon:
                R_actual = R_base * kappa
            else:
                R_actual = R_base
            v = np.random.multivariate_normal(np.zeros(self.dim_y), R_actual)

            y = self.C @ x + v
            xs[k] = x
            ys[k] = y.flatten()

        return xs, ys

    def generar_trayectoria_cauchy(self, T: int, Q: np.ndarray, gamma: float = 0.5,
                                     x0: np.ndarray | None = None) -> tuple:
        dim_x = self.dim_x
        xs = np.zeros((T, dim_x))
        ys = np.zeros((T, self.dim_y))

        if x0 is None:
            x0 = np.zeros(dim_x)
        x = x0.copy()

        for k in range(T):
            w = np.random.multivariate_normal(np.zeros(dim_x), Q)
            x = self.A @ x + w
            v = np.random.standard_cauchy(self.dim_y) * gamma
            y = self.C @ x + v
            xs[k] = x
            ys[k] = y.flatten()

        return xs, ys

    def generar_trayectoria_estep(self, T: int, Q: np.ndarray, R: np.ndarray,
                                   x0: np.ndarray | None = None,
                                   t_step: int = 50, step_amp: float = 5.0) -> tuple:
        dim_x = self.dim_x
        xs = np.zeros((T, dim_x))
        ys = np.zeros((T, self.dim_y))

        if x0 is None:
            x0 = np.zeros(dim_x)
        x = x0.copy()

        for k in range(T):
            if k == t_step:
                x[0] += step_amp
            w = np.random.multivariate_normal(np.zeros(dim_x), Q)
            x = self.A @ x + w
            v = np.random.multivariate_normal(np.zeros(self.dim_y), R)
            y = self.C @ x + v
            xs[k] = x
            ys[k] = y.flatten()

        return xs, ys
