import torch
import torch.nn as nn
import numpy as np


class KalmanNet(nn.Module):
    def __init__(self, dim_x: int = 2, dim_y: int = 1,
                 hidden_size: int = 32, num_layers: int = 2):
        super().__init__()
        self.dim_x = dim_x
        self.dim_y = dim_y

        self.input_size = dim_x + dim_y
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc_gain = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, dim_x * dim_y),
        )

    def forward(self, innovaciones: torch.Tensor,
                estados_pred: torch.Tensor) -> torch.Tensor:
        B, T, _ = innovaciones.shape
        features = torch.cat([innovaciones, estados_pred], dim=-1)

        gru_out, _ = self.gru(features)
        gain_params = self.fc_gain(gru_out)
        ganancias = gain_params.view(B, T, self.dim_x, self.dim_y)
        return ganancias


class KalmanNetFilter:
    def __init__(self, A: np.ndarray, C: np.ndarray,
                 Q: np.ndarray | None = None, R: np.ndarray | None = None):
        self.A = torch.tensor(A, dtype=torch.float32)
        self.C = torch.tensor(C, dtype=torch.float32)
        self.net = None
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

    def cargar_red(self, net: KalmanNet):
        self.net = net
        self.net.eval()

    @torch.no_grad()
    def filtrar(self, ys: np.ndarray, x0: np.ndarray,
                P0: np.ndarray) -> tuple:
        T = len(ys)
        ys_t = torch.tensor(ys, dtype=torch.float32).unsqueeze(0)
        x = torch.tensor(x0, dtype=torch.float32)
        P = torch.tensor(P0, dtype=torch.float32)
        A = self.A
        C = self.C

        xs_est = torch.zeros((1, T, self.dim_x))
        Ps_est = torch.zeros((1, T, self.dim_x, self.dim_x))

        innovaciones = []
        estados_pred = []

        for k in range(T):
            x_pred = A @ x
            P_pred = A @ P @ A.T + self.Q

            y_k = ys_t[0, k]
            innov = y_k - C @ x_pred

            innovaciones.append(innov)
            estados_pred.append(x_pred)

            x = x_pred
            P = P_pred

        innov_stack = torch.stack(innovaciones, dim=0).unsqueeze(0)
        pred_stack = torch.stack(estados_pred, dim=0).unsqueeze(0)
        ganancias = self.net(innov_stack, pred_stack)

        x = torch.tensor(x0, dtype=torch.float32)
        P = torch.tensor(P0, dtype=torch.float32)

        for k in range(T):
            x_pred = A @ x
            P_pred = A @ P @ A.T + self.Q

            y_k = ys_t[0, k]
            innov = y_k - C @ x_pred
            K = ganancias[0, k]

            x = x_pred + (K @ innov.unsqueeze(-1)).squeeze(-1)
            P = (torch.eye(self.dim_x) - K @ C) @ P_pred

            xs_est[0, k] = x
            Ps_est[0, k] = P

        return xs_est.squeeze(0).numpy(), Ps_est.squeeze(0).numpy()


def entrenar_kalmannet(modelo: KalmanNet, planta, Q_true: np.ndarray,
                        R_true: np.ndarray, T: int = 100,
                        n_epocas: int = 50, lote: int = 64,
                        lr: float = 1e-3, device: str = 'cpu'):
    modelo.to(device)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    A_t = torch.tensor(planta.A, dtype=torch.float32, device=device)
    C_t = torch.tensor(planta.C, dtype=torch.float32, device=device)
    Q_t = torch.tensor(Q_true, dtype=torch.float32, device=device)
    R_t = torch.tensor(R_true, dtype=torch.float32, device=device)

    historial_loss = []

    for epoca in range(n_epocas):
        modelo.train()
        loss_total = 0.0
        n_batches = 0

        for _ in range(lote):
            xs_np, ys_np = planta.generar_trayectoria_contaminada(
                T, Q_true, R_true, epsilon=0.1, kappa=20.0)

            xs = torch.tensor(xs_np, dtype=torch.float32, device=device)
            ys = torch.tensor(ys_np, dtype=torch.float32, device=device)

            x = torch.zeros(planta.dim_x, device=device)
            P = torch.eye(planta.dim_x, device=device) * 10

            xs_pred = torch.zeros(T, planta.dim_x, device=device)
            innovs = torch.zeros(T, planta.dim_y, device=device)

            for k in range(T):
                x_pred = A_t @ x
                P_pred = A_t @ P @ A_t.T + Q_t

                innov = ys[k] - C_t @ x_pred
                innovs[k] = innov

                x = x_pred
                P = P_pred
                xs_pred[k] = x_pred

            ganancias = modelo(
                innovs.unsqueeze(0),
                xs_pred.unsqueeze(0)
            )

            x = torch.zeros(planta.dim_x, device=device)
            xs_est = torch.zeros(T, planta.dim_x, device=device)

            for k in range(T):
                x_pred = A_t @ x
                innov = ys[k] - C_t @ x_pred
                K = ganancias[0, k]
                x = x_pred + (K @ innov.unsqueeze(-1)).squeeze(-1)
                xs_est[k] = x

            loss = loss_fn(xs_est, xs)
            optimizador.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()

            loss_total += loss.item()
            n_batches += 1

        loss_prom = loss_total / n_batches
        historial_loss.append(loss_prom)

        if (epoca + 1) % 10 == 0:
            print(f"  Epoca {epoca+1}/{n_epocas} | Loss: {loss_prom:.6f}")

    return historial_loss


if __name__ == '__main__':
    from src.planta import PlantaLineal

    np.random.seed(42)
    torch.manual_seed(42)

    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])
    R_true = np.diag([1.0])

    modelo = KalmanNet(dim_x=2, dim_y=1, hidden_size=32, num_layers=2)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"KalmanNet params: {n_params:,}")
    print(f"Tamaño estimado en disco (FP32): {n_params * 4 / 1024:.2f} KB")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Dispositivo: {device}")

    print("\nEntrenando KalmanNet (rapido para verificacion)...")
    hist_loss = entrenar_kalmannet(
        modelo, planta, Q_true, R_true,
        T=50, n_epocas=5, lote=8, lr=1e-3, device=device
    )
    print("  (Entrenamiento completo: recomendado 50 epocas, batch 64 en Colab)")

    filtro = KalmanNetFilter(planta.A, planta.C)
    filtro.cargar_red(modelo)

    from src.kalman_filter import FiltroKalman, FiltroKalmanRobusto
    from src.simulacion import rmse

    kf = FiltroKalman(planta.A, planta.C, Q_true, R_true)
    kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, R_true)

    xs_test, ys_test = planta.generar_trayectoria_contaminada(
        200, Q_true, R_true, epsilon=0.12, kappa=50.0)

    xs_kf, _ = kf.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)
    xs_rob, _ = kf_rob.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)
    xs_kn, _ = filtro.filtrar(ys_test, np.zeros(2), np.eye(2) * 10)

    print(f"\nResultados en test:")
    print(f"  KF estandar:     RMSE = {rmse(xs_test, xs_kf):.4f}")
    print(f"  KF Robusto:      RMSE = {rmse(xs_test, xs_rob):.4f}")
    print(f"  KalmanNet:       RMSE = {rmse(xs_test, xs_kn):.4f}")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path

    FIGS_DIR = Path(__file__).resolve().parent.parent / "figs"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist_loss, linewidth=2)
    ax.set_xlabel('Epoca', fontsize=12)
    ax.set_ylabel('MSE Loss', fontsize=12)
    ax.set_title('Curva de entrenamiento KalmanNet', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "kalmannet_training.pdf", dpi=150)
    plt.close(fig)
    print(f"\n[OK] Curva de entrenamiento guardada")
