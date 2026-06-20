import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import time
import json

from src.planta import PlantaLineal
from src.kalman_filter import FiltroKalman, FiltroKalmanRobusto, FiltroKalmanAdaptativo
from src.kalmannet import KalmanNet, KalmanNetFilter, entrenar_kalmannet
from src.tsi import PreFiltroCNN, TwoStageFilter, entrenar_prefiltro
from src.simulacion import rmse

FIGS_DIR = Path(__file__).resolve().parent.parent / "figs"
FIGS_DIR.mkdir(exist_ok=True)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

np.random.seed(42)


def grid_experimentos():
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])
    R_base = np.diag([1.0])

    snr_dbs = np.arange(-15, 16, 5)
    epsilon = 0.12
    kappa = 50.0
    T = 200

    print("=== Grid de Experimentos ===")
    print(f"SNRs: {snr_dbs}")
    print(f"Ruido contaminado: epsilon={epsilon}, kappa={kappa}")
    print()

    resultados = {
        'snr_dbs': snr_dbs.tolist(),
        'rmse_kf': [],
        'rmse_rob': [],
        'rmse_adp': [],
        'tiempo_kf': [],
        'tiempo_rob': [],
        'tiempo_adp': [],
    }

    for snr_db in snr_dbs:
        snr = 10 ** (snr_db / 10)
        R_actual = R_base * (1.0 / snr)

        err_kf, err_rob, err_adp = [], [], []
        t_kf, t_rob, t_adp = [], [], []

        for _ in range(20):
            xs, ys = planta.generar_trayectoria_contaminada(
                T, Q_true, R_actual, epsilon=epsilon, kappa=kappa)

            t0 = time.perf_counter()
            kf = FiltroKalman(planta.A, planta.C, Q_true, R_actual)
            xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            t_kf.append(time.perf_counter() - t0)
            err_kf.append(rmse(xs, xs_kf))

            t0 = time.perf_counter()
            kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, R_actual)
            xs_rob, _ = kf_rob.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            t_rob.append(time.perf_counter() - t0)
            err_rob.append(rmse(xs, xs_rob))

            t0 = time.perf_counter()
            kf_adp = FiltroKalmanAdaptativo(
                planta.A, planta.C, Q_true, R_actual, alpha=0.9, ventana=15)
            xs_adp, _ = kf_adp.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            t_adp.append(time.perf_counter() - t0)
            err_adp.append(rmse(xs, xs_adp))

        resultados['rmse_kf'].append(np.mean(err_kf))
        resultados['rmse_rob'].append(np.mean(err_rob))
        resultados['rmse_adp'].append(np.mean(err_adp))
        resultados['tiempo_kf'].append(np.mean(t_kf))
        resultados['tiempo_rob'].append(np.mean(t_rob))
        resultados['tiempo_adp'].append(np.mean(t_adp))

        print(f"SNR {snr_db:+3d} dB | KF: {np.mean(err_kf):.4f} "
              f"| Rob: {np.mean(err_rob):.4f} | Adp: {np.mean(err_adp):.4f}")

    with open(DATA_DIR / 'resultados_grid.json', 'w') as f:
        json.dump(resultados, f, indent=2)
    print(f"\n[OK] Resultados guardados en {DATA_DIR / 'resultados_grid.json'}")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(snr_dbs, resultados['rmse_kf'], 'o-', label='KF Estandar',
            color='#e74c3c', linewidth=2, markersize=8)
    ax.plot(snr_dbs, resultados['rmse_rob'], 's--', label='KF Robusto (Huber)',
            color='#3498db', linewidth=2, markersize=8)
    ax.plot(snr_dbs, resultados['rmse_adp'], '^-.', label='KF Adaptativo',
            color='#2ecc71', linewidth=2, markersize=8)
    ax.set_xlabel('SNR (dB)', fontsize=14)
    ax.set_ylabel('RMSE (media sobre 20 trials)', fontsize=14)
    ax.set_title('Comparacion de Filtros: RMSE vs SNR\n'
                 '(Ruido Contaminado)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.axvline(0, color='gray', linestyle=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "grid_comparacion.pdf", dpi=150)
    fig.savefig(FIGS_DIR / "grid_comparacion.png", dpi=150)
    plt.close(fig)
    print(f"[OK] Grafico: {FIGS_DIR / 'grid_comparacion.pdf'}")

    return resultados


if __name__ == '__main__':
    resultados = grid_experimentos()

    print("\n=== Tabla comparativa ===")
    print(f"{'SNR (dB)':<10} {'KF':<12} {'Robusto':<12} {'Adaptativo':<12}")
    print("-" * 46)
    for i, snr in enumerate(resultados['snr_dbs']):
        print(f"{snr:<+10} {resultados['rmse_kf'][i]:<12.4f} "
              f"{resultados['rmse_rob'][i]:<12.4f} {resultados['rmse_adp'][i]:<12.4f}")
