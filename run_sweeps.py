import time

from train_dqn_aco import train_aco


SEMILLAS = [0, 1, 2, 3, 4]


EPISODIOS = 15


def nombre_float_seguro(valor):
   
    return str(valor).replace(".", "p").replace("-", "m")


def ejecutar_barrido_learning_rate():
   
    tasas_aprendizaje = [1e-4, 5e-4, 1e-3]

    print("=" * 70)
    print("Barrido RL: learning_rate")
    print("=" * 70)

    for tasa_aprendizaje in tasas_aprendizaje:
        nombre_lr = nombre_float_seguro(tasa_aprendizaje)

        for semilla in SEMILLAS:
            print()
            print(f"--- LR sweep | lr={tasa_aprendizaje} | seed={semilla} ---")

            train_aco(
                seed=semilla,
                episodes=EPISODIOS,
                hidden_size=128,
                lr=tasa_aprendizaje,
                gamma=0.99,
                batch_size=64,
                rho=0.2,
                guided_fraction=0.5,
                alpha=1.0,
                n_bins=6,
                output_dir=f"logs/sweeps/lr_{nombre_lr}"
            )


def ejecutar_barrido_rho():
   
    tasas_evaporacion = [0.05, 0.2, 0.5]

    print("=" * 70)
    print("Barrido bioinspirado: rho")
    print("=" * 70)

    for tasa_evaporacion in tasas_evaporacion:
        nombre_rho = nombre_float_seguro(tasa_evaporacion)

        for semilla in SEMILLAS:
            print()
            print(f"--- Rho sweep | rho={tasa_evaporacion} | seed={semilla} ---")

            train_aco(
                seed=semilla,
                episodes=EPISODIOS,
                hidden_size=128,
                lr=1e-3,
                gamma=0.99,
                batch_size=64,
                rho=tasa_evaporacion,
                guided_fraction=0.5,
                alpha=1.0,
                n_bins=6,
                output_dir=f"logs/sweeps/rho_{nombre_rho}"
            )


def ejecutar_barrido_tamano_red():
 
    tamanos_red = [64, 128]

    print("=" * 70)
    print("Barrido estructural: hidden_size")
    print("=" * 70)

    for tamano_red in tamanos_red:
        for semilla in SEMILLAS:
            print()
            print(f"--- Hidden sweep | hidden_size={tamano_red} | seed={semilla} ---")

            train_aco(
                seed=semilla,
                episodes=EPISODIOS,
                hidden_size=tamano_red,
                lr=1e-3,
                gamma=0.99,
                batch_size=64,
                rho=0.2,
                guided_fraction=0.5,
                alpha=1.0,
                n_bins=6,
                output_dir=f"logs/sweeps/hidden_{tamano_red}"
            )


def main():
    tiempo_inicio = time.time()

    print("=" * 70)
    print("PASO 9: Barridos de hiperparámetros")
    print("=" * 70)
    print(f"Semillas: {SEMILLAS}")
    print(f"Episodios por ejecución: {EPISODIOS}")
    print()

    ejecutar_barrido_learning_rate()
    ejecutar_barrido_rho()
    ejecutar_barrido_tamano_red()

    tiempo_total = time.time() - tiempo_inicio

    print()
    print("=" * 70)
    print("Barridos terminados")
    print(f"Tiempo total: {tiempo_total / 60:.2f} minutos")
    print("=" * 70)


if __name__ == "__main__":
    main()