import numpy as np

class FiltroKalman:
    def __init__(self, A: np.ndarray, C: np.ndarray, Q: np.ndarray, R: np.ndarray):
        self.A = A
        self.C = C
        self.Q = Q
        self.R = R
        self.dim_x = A.shape[0]
        self.dim_y = C.shape[0]

    def filtrar(self, ys: np.ndarray, x0: np.ndarray, P0: np.ndarray) -> tuple:
        T = len(ys)
        dim_x = self.dim_x
        xs_est = np.zeros((T, dim_x))
        Ps_est = np.zeros((T, dim_x, dim_x))

        x = x0.copy()
        P = P0.copy()

        for k in range(T):
            x = self.A @ x
            P = self.A @ P @ self.A.T + self.Q

            y = ys[k]
            innov = y - self.C @ x
            S = self.C @ P @ self.C.T + self.R
            K = P @ self.C.T @ np.linalg.inv(S)

            x = x + K @ innov
            P = (np.eye(dim_x) - K @ self.C) @ P

            xs_est[k] = x
            Ps_est[k] = P

        return xs_est, Ps_est


class FiltroKalmanRobusto:
    def __init__(self, A: np.ndarray, C: np.ndarray, Q: np.ndarray, R: np.ndarray,
                 delta: float = 1.345):
        self.A = A
        self.C = C
        self.Q = Q
        self.R = R
        self.delta = delta
        self.dim_x = A.shape[0]
        self.dim_y = C.shape[0]

    def filtrar(self, ys: np.ndarray, x0: np.ndarray, P0: np.ndarray) -> tuple:
        T = len(ys)
        dim_x = self.dim_x
        xs_est = np.zeros((T, dim_x))
        Ps_est = np.zeros((T, dim_x, dim_x))

        x = x0.copy()
        P = P0.copy()

        for k in range(T):
            x = self.A @ x
            P = self.A @ P @ self.A.T + self.Q

            y = ys[k]
            innov = y - self.C @ x
            S = self.C @ P @ self.C.T + self.R
            S_inv = 1.0 / (S + 1e-10)

            d = innov * np.sqrt(S_inv)
            w = np.where(np.abs(d) <= self.delta,
                         1.0,
                         self.delta / (np.abs(d) + 1e-10))
            innov_rob = innov * w

            K = P @ self.C.T * S_inv
            x = x + (K @ innov_rob).flatten()
            P = (np.eye(dim_x) - K @ self.C) @ P

            xs_est[k] = x
            Ps_est[k] = P

        return xs_est, Ps_est


class FiltroKalmanAdaptativo:
    def __init__(self, A: np.ndarray, C: np.ndarray, Q_base: np.ndarray, R_base: np.ndarray,
                 alpha: float = 0.95, ventana: int = 20):
        self.A = A
        self.C = C
        self.Q = Q_base
        self.R = R_base
        self.alpha = alpha
        self.ventana = ventana
        self.dim_x = A.shape[0]
        self.dim_y = C.shape[0]
        self._innov_buffer = []

    def filtrar(self, ys: np.ndarray, x0: np.ndarray, P0: np.ndarray) -> tuple:
        T = len(ys)
        dim_x = self.dim_x
        xs_est = np.zeros((T, dim_x))
        Ps_est = np.zeros((T, dim_x, dim_x))

        x = x0.copy()
        P = P0.copy()
        self._innov_buffer = []

        for k in range(T):
            x = self.A @ x
            P = self.A @ P @ self.A.T + self.Q

            y = ys[k]
            innov = y - self.C @ x
            self._innov_buffer.append(innov.flatten())
            if len(self._innov_buffer) > self.ventana:
                self._innov_buffer.pop(0)

            innov_hist = np.array(self._innov_buffer)
            R_est = np.cov(innov_hist.T) if innov_hist.shape[0] > 1 else self.R
            R_adapt = self.alpha * self.R + (1 - self.alpha) * R_est

            S = self.C @ P @ self.C.T + R_adapt
            K = P @ self.C.T @ np.linalg.inv(S)

            x = x + K @ innov
            P = (np.eye(dim_x) - K @ self.C) @ P

            xs_est[k] = x
            Ps_est[k] = P

        return xs_est, Ps_est
