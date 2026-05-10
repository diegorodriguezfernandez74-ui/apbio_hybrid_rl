import time

from train_dqn_baseline import train_baseline
from train_dqn_aco import train_aco


SEMILLAS = [0, 1, 2, 3, 4]


EPISODIOS = 100


def main():
    tiempo_inicio = time.time()

    print("=" * 70)
    print("PASO 7: Experimentos principales con 5 semillas")
    print("=" * 70)
    print(f"Semillas: {SEMILLAS}")
    print(f"Episodios por ejecución: {EPISODIOS}")
    print()



    print("=" * 70)
    print("Entrenando BASELINE: DQN estándar")
    print("=" * 70)

    for semilla in SEMILLAS:
        print()
        print(f"--- Baseline seed {semilla} ---")

        train_baseline(
            seed=semilla,
            episodes=EPISODIOS,
            hidden_size=128,
            lr=1e-3,
            gamma=0.99,
            batch_size=64,
            output_dir="logs/final/baseline"
        )


    print()
    print("=" * 70)
    print("Entrenando HÍBRIDO: DQN + ACO Pheromone Replay")
    print("=" * 70)

    for semilla in SEMILLAS:
        print()
        print(f"--- ACO seed {semilla} ---")

        train_aco(
            seed=semilla,
            episodes=EPISODIOS,
            hidden_size=128,
            lr=1e-3,
            gamma=0.99,
            batch_size=64,
            rho=0.2,
            guided_fraction=0.5,
            alpha=1.0,
            n_bins=6,
            output_dir="logs/final/aco"
        )

    tiempo_total = time.time() - tiempo_inicio

    print()
    print("=" * 70)
    print("Experimentos principales terminados")
    print(f"Tiempo total: {tiempo_total / 60:.2f} minutos")
    print("=" * 70)

    print()
    print("Archivos generados:")
    print("logs/final/baseline/baseline_seed_0.csv ... baseline_seed_4.csv")
    print("logs/final/aco/aco_seed_0.csv ... aco_seed_4.csv")


if __name__ == "__main__":
    main()