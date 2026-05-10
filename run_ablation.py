import time

from train_dqn_aco import train_aco


SEMILLAS = [0, 1, 2, 3, 4]

EPISODIOS = 100


def main():
    tiempo_inicio = time.time()

    print("=" * 70)
    print("PASO 8: Ablación - DQN + ACO sin evaporación")
    print("=" * 70)
    print(f"Semillas: {SEMILLAS}")
    print(f"Episodios por ejecución: {EPISODIOS}")
    print("Configuración de ablación: rho = 0.0")
    print()

    for semilla in SEMILLAS:
        print()
        print(f"--- ACO sin evaporación seed {semilla} ---")

        train_aco(
            seed=semilla,
            episodes=EPISODIOS,
            hidden_size=128,
            lr=1e-3,
            gamma=0.99,
            batch_size=64,
            rho=0.0,
            guided_fraction=0.5,
            alpha=1.0,
            n_bins=6,
            output_dir="logs/final/aco_no_evap"
        )

    tiempo_total = time.time() - tiempo_inicio

    print()
    print("=" * 70)
    print("Ablación terminada")
    print(f"Tiempo total: {tiempo_total / 60:.2f} minutos")
    print("=" * 70)

    print()
    print("Archivos generados:")
    print("logs/final/aco_no_evap/aco_seed_0.csv ... aco_seed_4.csv")


if __name__ == "__main__":
    main()