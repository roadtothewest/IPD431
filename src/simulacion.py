import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import time

from src.planta import PlantaLineal
from src.kalman_filter import FiltroKalman, FiltroKalmanRobusto, FiltroKalmanAdaptativo

FIGS_DIR = Path(__file__).resolve().parent.parent / "figs"
FIGS_DIR.mkdir(exist_ok=True)


def rmse(x_true: np.ndarray, x_est: np.ndarray) -> float:
    return np.sqrt(np.mean((x_true - x_est) ** 2))


def simular_gaussiano(T: int = 200, n_trials: int = 30):
    """Muestra que KF es optimo bajo ruido Gaussiano -- no hay divergencia."""
    print("=== Escenario 1: Ruido Gaussiano (KF deberia ser optimo) ===")
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])

    snr_dbs = np.arange(-15, 16, 5)
    rmse_kf_list = []

    for snr_db in snr_dbs:
        snr = 10 ** (snr_db / 10)
        R_true = np.diag([1.0 / snr])
        errs = []

        for _ in range(n_trials):
            xs, ys = planta.generar_trayectoria(T, Q_true, R_true)
            kf = FiltroKalman(planta.A, planta.C, Q_true, R_true)
            xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            errs.append(rmse(xs, xs_kf))

        rmse_kf_list.append(np.mean(errs))
        print(f"  SNR {snr_db:+3d} dB | KF (matched): {rmse_kf_list[-1]:.4f}")

    return snr_dbs, rmse_kf_list


def simular_divergencia_no_gaussiana(T: int = 200, n_trials: int = 50):
    """
    Escenario clave: ruido contaminado (non-Gaussian).
    La mayoria del tiempo el ruido es pequeno, pero con probabilidad epsilon
    hay un outlier enorme que 'ciega' al KF y hace diverger la covarianza.
    """
    print("\n=== Escenario 2: Ruido Contaminado (Non-Gaussian) ===")
    print("  El KF clasico asume Gaussianidad y falla ante outliers\n")
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])
    R_base = np.diag([1.0])

    epsilon = 0.12
    kappa = 50.0

    rmse_kf = []
    rmse_rob = []
    rmse_adp = []

    for trial in range(n_trials):
        xs, ys = planta.generar_trayectoria_contaminada(
            T, Q_true, R_base, epsilon=epsilon, kappa=kappa)

        kf = FiltroKalman(planta.A, planta.C, Q_true, R_base)
        xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)

        kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, R_base)
        xs_rob, _ = kf_rob.filtrar(ys, np.zeros(2), np.eye(2) * 10)

        kf_adp = FiltroKalmanAdaptativo(
            planta.A, planta.C, Q_true, R_base, alpha=0.9, ventana=15)
        xs_adp, _ = kf_adp.filtrar(ys, np.zeros(2), np.eye(2) * 10)

        rmse_kf.append(rmse(xs, xs_kf))
        rmse_rob.append(rmse(xs, xs_rob))
        rmse_adp.append(rmse(xs, xs_adp))

        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial+1}/{n_trials} | KF: {rmse_kf[-1]:.3f} | Rob: {rmse_rob[-1]:.3f} | Adp: {rmse_adp[-1]:.3f}")

    media_kf, std_kf = np.mean(rmse_kf), np.std(rmse_kf)
    media_rob, std_rob = np.mean(rmse_rob), np.std(rmse_rob)
    media_adp, std_adp = np.mean(rmse_adp), np.std(rmse_adp)

    print(f"\n  Resultados (media +- std):")
    print(f"  KF estandar:     {media_kf:.3f} +- {std_kf:.3f}")
    print(f"  KF Robusto:      {media_rob:.3f} +- {std_rob:.3f}")
    print(f"  KF Adaptativo:   {media_adp:.3f} +- {std_adp:.3f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ['KF Estandar', 'KF Robusto (Huber)', 'KF Adaptativo']
    means = [media_kf, media_rob, media_adp]
    stds = [std_kf, std_rob, std_adp]
    colors = ['#e74c3c', '#3498db', '#2ecc71']

    xpos = np.arange(len(labels))
    bars = ax.bar(xpos, means, yerr=stds, capsize=8, color=colors, alpha=0.8, width=0.5)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('RMSE', fontsize=13)
    ax.set_title('Divergencia del KF bajo Ruido Contaminado\n'
                 f'(epsilon={epsilon}, kappa={kappa})',
                 fontsize=13, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "divergencia_no_gaussiana.pdf", dpi=150)
    fig.savefig(FIGS_DIR / "divergencia_no_gaussiana.png", dpi=150)
    plt.close(fig)
    print(f"\n[OK] Grafico: {FIGS_DIR / 'divergencia_no_gaussiana.pdf'}")

    return rmse_kf, rmse_rob, rmse_adp


def simular_divergencia_cauchy(T: int = 100, n_trials: int = 30):
    """Ruido Cauchy (varianza infinita). KF diverge completamente."""
    print("\n=== Escenario 2b: Ruido Cauchy (varianza infinita) ===")
    print("  El KF asume varianza finita -> divergencia total\n")
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])

    rmse_kf = []
    rmse_rob = []

    for trial in range(n_trials):
        xs, ys = planta.generar_trayectoria_cauchy(T, Q_true, gamma=0.3)

        kf = FiltroKalman(planta.A, planta.C, Q_true, np.diag([0.5]))
        try:
            xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            rmse_kf.append(rmse(xs, xs_kf))
        except:
            rmse_kf.append(1e6)

        kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, np.diag([0.5]))
        try:
            xs_rob, _ = kf_rob.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            rmse_rob.append(rmse(xs, xs_rob))
        except:
            rmse_rob.append(1e6)

        if (trial + 1) % 10 == 0:
            print(f"  Trial {trial+1}/{n_trials} | KF: {rmse_kf[-1]:.3f} | Rob: {rmse_rob[-1]:.3f}")

    q_kf = np.percentile(rmse_kf, [25, 50, 75])
    q_rob = np.percentile(rmse_rob, [25, 50, 75])
    print(f"\n  KF estandar:     mediana={q_kf[1]:.3f}  [Q1={q_kf[0]:.3f}, Q3={q_kf[2]:.3f}]")
    print(f"  KF Robusto:      mediana={q_rob[1]:.3f}  [Q1={q_rob[0]:.3f}, Q3={q_rob[2]:.3f}]")

    n_fail_kf = np.sum(np.array(rmse_kf) > 1e3)
    n_fail_rob = np.sum(np.array(rmse_rob) > 1e3)
    print(f"  Divergencias (>1e3): KF={n_fail_kf}/{n_trials}  Rob={n_fail_rob}/{n_trials}")

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot([rmse_kf, rmse_rob],
                    patch_artist=True, showfliers=False)
    ax.set_xticklabels(['KF Estandar', 'KF Robusto (Huber)'])
    bp['boxes'][0].set_facecolor('#e74c3c')
    bp['boxes'][1].set_facecolor('#3498db')
    ax.set_ylabel('RMSE', fontsize=13)
    ax.set_title('Divergencia del KF bajo Ruido Cauchy (varianza infinita)',
                  fontsize=13, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "divergencia_cauchy.pdf", dpi=150)
    fig.savefig(FIGS_DIR / "divergencia_cauchy.png", dpi=150)
    plt.close(fig)
    print(f"\n[OK] Grafico: {FIGS_DIR / 'divergencia_cauchy.pdf'}")

    return rmse_kf, rmse_rob


def simular_divergencia_snr(T: int = 200, n_trials: int = 30):
    """
    Escenario KF con Q/R desajustados intencionalmente.
    Demostramos que cuando el ruido real es mayor que el modelado,
    el KF se vuelve 'conservador' y rechaza las mediciones.
    """
    print("\n=== Escenario 3: Desajuste Q/R (KF con modelo incorrecto) ===")
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])

    snr_dbs = np.arange(-20, 21, 5)
    rmse_kf_match = []
    rmse_kf_mismatch = []

    for snr_db in snr_dbs:
        snr = 10 ** (snr_db / 10)
        R_true = np.diag([1.0 / snr])
        R_modelado = np.diag([0.1 / snr])

        err_match, err_mismatch = [], []

        for _ in range(n_trials):
            xs, ys = planta.generar_trayectoria(T, Q_true, R_true)

            kf = FiltroKalman(planta.A, planta.C, Q_true, R_true)
            xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            err_match.append(rmse(xs, xs_kf))

            kf_bad = FiltroKalman(planta.A, planta.C, Q_true, R_modelado)
            xs_bad, _ = kf_bad.filtrar(ys, np.zeros(2), np.eye(2) * 10)
            err_mismatch.append(rmse(xs, xs_bad))

        rmse_kf_match.append(np.mean(err_match))
        rmse_kf_mismatch.append(np.mean(err_mismatch))
        print(f"  SNR {snr_db:+3d} dB | KF match: {rmse_kf_match[-1]:.3f} | "
              f"KF mismatch: {rmse_kf_mismatch[-1]:.3f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(snr_dbs, rmse_kf_match, 'o-', label='KF Q/R correcto', color='#2ecc71', linewidth=2)
    ax.plot(snr_dbs, rmse_kf_mismatch, 's--', label='KF Q/R desajustado (R subestimado)',
            color='#e74c3c', linewidth=2)
    ax.set_xlabel('SNR (dB)', fontsize=13)
    ax.set_ylabel('RMSE', fontsize=13)
    ax.set_title('Efecto del desajuste de Q/R en el KF', fontsize=13, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "divergencia_kf_mismatch.pdf", dpi=150)
    fig.savefig(FIGS_DIR / "divergencia_kf_mismatch.png", dpi=150)
    plt.close(fig)
    print(f"\n[OK] Grafico: {FIGS_DIR / 'divergencia_kf_mismatch.pdf'}")

    return snr_dbs, rmse_kf_match, rmse_kf_mismatch


def simular_ejemplo_temporal(T: int = 100):
    """Un solo rollout que muestra el comportamiento visualmente."""
    print("\n=== Ejemplo Temporal (rollout unico) ===")
    planta = PlantaLineal(dt=1.0)
    Q_true = np.diag([0.1, 0.05])
    R_base = np.diag([1.0])

    xs, ys = planta.generar_trayectoria_contaminada(
        T, Q_true, R_base, epsilon=0.12, kappa=50.0)

    kf = FiltroKalman(planta.A, planta.C, Q_true, R_base)
    xs_kf, _ = kf.filtrar(ys, np.zeros(2), np.eye(2) * 10)

    kf_rob = FiltroKalmanRobusto(planta.A, planta.C, Q_true, R_base)
    xs_rob, _ = kf_rob.filtrar(ys, np.zeros(2), np.eye(2) * 10)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(xs[:, 0], label='Estado real (posicion)', color='black', linewidth=2)
    axes[0].plot(xs_kf[:, 0], label='KF estandar', color='#e74c3c', linewidth=1.5, alpha=0.8)
    axes[0].plot(xs_rob[:, 0], label='KF Robusto (Huber)', color='#3498db', linewidth=1.5, alpha=0.8)
    axes[0].set_ylabel('Posicion', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title('Estimacion de estado bajo ruido contaminado', fontsize=13, fontweight='bold')

    axes[1].plot(xs[:, 1], label='Estado real (velocidad)', color='black', linewidth=2)
    axes[1].plot(xs_kf[:, 1], label='KF estandar', color='#e74c3c', linewidth=1.5, alpha=0.8)
    axes[1].plot(xs_rob[:, 1], label='KF Robusto (Huber)', color='#3498db', linewidth=1.5, alpha=0.8)
    axes[1].set_ylabel('Velocidad', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    observaciones = ys.flatten()
    axes[2].plot(observaciones, label='Observaciones y_k', color='gray', alpha=0.6, linewidth=0.8)
    axes[2].set_xlabel('Time step k', fontsize=12)
    axes[2].set_ylabel('y_k', fontsize=12)
    axes[2].legend(fontsize=11)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "ejemplo_temporal.pdf", dpi=150)
    fig.savefig(FIGS_DIR / "ejemplo_temporal.png", dpi=150)
    plt.close(fig)
    print(f"[OK] Grafico: {FIGS_DIR / 'ejemplo_temporal.pdf'}")

    rmse_kf_val = rmse(xs, xs_kf)
    rmse_rob_val = rmse(xs, xs_rob)
    print(f"  RMSE KF: {rmse_kf_val:.4f} | RMSE Robusto: {rmse_rob_val:.4f}")
    mejora = (1 - rmse_rob_val / rmse_kf_val) * 100
    print(f"  Mejora relativa del KF Robusto: {mejora:.1f}%")


if __name__ == '__main__':
    np.random.seed(42)

    simular_gaussiano(T=200, n_trials=30)
    simular_divergencia_no_gaussiana(T=200, n_trials=50)
    simular_divergencia_cauchy(T=100, n_trials=30)
    simular_divergencia_snr(T=200, n_trials=30)
    simular_ejemplo_temporal(T=100)

    print("\n=== Todas las simulaciones completadas ===")
