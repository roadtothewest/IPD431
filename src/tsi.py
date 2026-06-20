import torch
import torch.nn as nn
import numpy as np


class PreFiltroCNN(nn.Module):
    def __init__(self, dim_y: int = 1, dim_x: int = 2,
                 hidden: int = 16, kernel: int = 5):
        super().__init__()
        self.dim_y = dim_y
        self.dim_x = dim_x

        self.cnn = nn.Sequential(
            nn.Conv1d(dim_y, hidden, kernel_size=kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, dim_y, kernel_size=kernel, padding=kernel // 2),
        )

    def forward(self, y_hist: torch.Tensor) -> torch.Tensor:
        residual = y_hist
        out = self.cnn(y_hist)
        return out + residual


class TwoStageFilter:
    def __init__(self, A: np.ndarray, C: np.ndarray,
                 Q: np.ndarray | None = None, R: np.ndarray | None = None):
        self.A = torch.tensor(A, dtype=torch.float32)
        self.C = torch.tensor(C, dtype=torch.float32)
        self.prefiltro = None
        self.dim_x = A.shape[0]
        self.dim_y = C.shape[0]

        if Q is not None:
            self.Q = torch.tensor(Q, dtype=torch.float32)
        else:
            self.Q = torch.eye(self.dim_x) * 0.01

        if R is not None:
            self.R = torch.tensor(R, dtype=torch.float32)
        else:
            self.R = torch.eye(self.dim_y) * 0.1

    def cargar_prefiltro(self, net: PreFiltroCNN):
        self.prefiltro = net
        self.prefiltro.eval()

    @torch.no_grad()
    def filtrar(self, ys: np.ndarray, x0: np.ndarray,
                P0: np.ndarray) -> tuple:
        T = len(ys)
        ys_t = torch.tensor(ys, dtype=torch.float32)

        if self.prefiltro is not None:
            ys_t = ys_t.T.unsqueeze(0)
            ys_clean = self.prefiltro(ys_t)
            ys_clean = ys_clean.squeeze(0).T
        else:
            ys_clean = ys_t

        x = torch.tensor(x0, dtype=torch.float32)
        P = torch.tensor(P0, dtype=torch.float32)
        A = self.A
        C = self.C

        xs_est = torch.zeros((T, self.dim_x))
        Ps_est = torch.zeros((T, self.dim_x, self.dim_x))

        for k in range(T):
            x = A @ x
            P = A @ P @ A.T + self.Q

            y_k = ys_clean[k]
            innov = y_k - C @ x
            S = C @ P @ C.T + self.R
            K = P @ C.T @ torch.linalg.inv(S)

            x = x + (K @ innov.unsqueeze(-1)).squeeze(-1)
            P = (torch.eye(self.dim_x) - K @ C) @ P

            xs_est[k] = x
            Ps_est[k] = P

        return xs_est.numpy(), Ps_est.numpy()


def entrenar_prefiltro(modelo: PreFiltroCNN, planta, Q_true: np.ndarray,
                        R_true: np.ndarray, T: int = 200,
                        n_epocas: int = 30, lote: int = 32,
                        lr: float = 1e-3, device: str = 'cpu'):
    modelo.to(device)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    C_t = torch.tensor(planta.C, dtype=torch.float32, device=device)
    historial_loss = []

    for epoca in range(n_epocas):
        modelo.train()
        loss_total = 0.0

        for _ in range(lote):
            xs_np, ys_np = planta.generar_trayectoria_contaminada(
                T, Q_true, R_true, epsilon=0.12, kappa=50.0)

            ys_t = torch.tensor(ys_np.T, dtype=torch.float32, device=device).unsqueeze(0)
            xs_t = torch.tensor(xs_np, dtype=torch.float32, device=device)
            ys_est = modelo(ys_t).squeeze(0)

            y_hat = (C_t @ xs_t.T.unsqueeze(0)).squeeze(0)
            loss = loss_fn(ys_est, y_hat)

            optimizador.zero_grad()
            loss.backward()
            optimizador.step()

            loss_total += loss.item()

        loss_prom = loss_total / lote
        historial_loss.append(loss_prom)

        if (epoca + 1) % 10 == 0:
            print(f"  Epoca {epoca+1}/{n_epocas} | Loss: {loss_prom:.6f}")

    return historial_loss


if __name__ == '__main__':
    from src.planta import PlantaLineal
    from src.kalman_filter import FiltroKalman, FiltroKalmanRobusto

    np.random.seed(42)
    torch.manual_seed(42)

    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])
    R_true = np.diag([1.0])

    prefiltro = PreFiltroCNN(dim_y=1, dim_x=2, hidden=16, kernel=5)
    n_params = sum(p.numel() for p in prefiltro.parameters())
    print(f"PreFiltroCNN params: {n_params:,}")
    print(f"Tamaño estimado en disco (FP32): {n_params * 4 / 1024:.2f} KB")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Dispositivo: {device}")

    print("\nEntrenando pre-filtro CNN...")
    hist_loss = entrenar_prefiltro(
        prefiltro, planta, Q_true, R_true,
        T=200, n_epocas=5, lote=8, lr=1e-3, device=device
    )
    print("  (Entrenamiento completo: recomendado 30 epocas, batch 32 en Colab)")

    tsi = TwoStageFilter(planta.A, planta.C, Q_true, R_true)
    tsi.cargar_prefiltro(prefiltro)

    from src.simulacion import rmse

    kf = FiltroKalman(planta.A, planta.C, Q_true, R_true)
    kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, R_true)

    xs_test, ys_test = planta.generar_trayectoria_contaminada(
        200, Q_true, R_true, epsilon=0.12, kappa=50.0)

    xs_kf, _ = kf.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)
    xs_rob, _ = kf_rob.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)
    xs_tsi, _ = tsi.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)

    print(f"\nResultados en test:")
    print(f"  KF estandar:       RMSE = {rmse(xs_test, xs_kf):.4f}")
    print(f"  KF Robusto:        RMSE = {rmse(xs_test, xs_rob):.4f}")
    print(f"  Two-Stage (TSI):   RMSE = {rmse(xs_test, xs_tsi):.4f}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path

    FIGS_DIR = Path(__file__).resolve().parent.parent / "figs"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist_loss, linewidth=2)
    ax.set_xlabel('Epoca', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('Curva de entrenamiento Pre-Filtro CNN (TSI)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "tsi_training.pdf", dpi=150)
    plt.close(fig)
    print(f"\n[OK] Curva de entrenamiento TSI guardada")
