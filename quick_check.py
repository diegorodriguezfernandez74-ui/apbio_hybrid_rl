import os
import pandas as pd
import matplotlib.pyplot as plt


RUTA_BASELINE = "logs/baseline/baseline_seed_0.csv"
RUTA_ACO = "logs/aco/aco_seed_0.csv"
CARPETA_FIGURAS = "figures"


def suavizar(serie, ventana=10):
    return serie.rolling(window=ventana, min_periods=1).mean()


def main():
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)

    if not os.path.exists(RUTA_BASELINE):
        raise FileNotFoundError(f"No existe el CSV baseline: {RUTA_BASELINE}")

    if not os.path.exists(RUTA_ACO):
        raise FileNotFoundError(f"No existe el CSV ACO: {RUTA_ACO}")

    datos_baseline = pd.read_csv(RUTA_BASELINE)
    datos_aco = pd.read_csv(RUTA_ACO)

    print("CSV baseline cargado correctamente")
    print("Columnas baseline:")
    print(list(datos_baseline.columns))
    print()

    print("CSV ACO cargado correctamente")
    print("Columnas ACO:")
    print(list(datos_aco.columns))
    print()

    print("Resumen baseline:")
    print(datos_baseline[["episode", "return", "epsilon", "loss", "mean_q"]].tail())
    print()

    print("Resumen ACO:")

    columnas_aco = [
        "episode",
        "return",
        "epsilon",
        "loss",
        "mean_q",
        "mean_td_error",
        "pheromone_mean",
        "pheromone_max",
        "pheromone_concentration",
        "guided_samples",
        "random_samples",
    ]

    columnas_aco_existentes = [
        columna for columna in columnas_aco
        if columna in datos_aco.columns
    ]

    print(datos_aco[columnas_aco_existentes].tail())
    print()



    plt.figure(figsize=(10, 6))

    plt.plot(
        datos_baseline["episode"],
        suavizar(datos_baseline["return"], ventana=10),
        label="DQN baseline",
        linewidth=2,
    )

    plt.plot(
        datos_aco["episode"],
        suavizar(datos_aco["return"], ventana=10),
        label="DQN + ACO",
        linewidth=2,
    )

    plt.xlabel("Episodio")
    plt.ylabel("Retorno suavizado")
    plt.title("Prueba rápida: DQN baseline vs DQN + ACO")
    plt.legend()
    plt.grid(True, alpha=0.3)

    ruta_figura_retornos = os.path.join(
        CARPETA_FIGURAS,
        "quick_check_returns.png"
    )

    plt.savefig(ruta_figura_retornos, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada en: {ruta_figura_retornos}")



    columnas_feromonas_necesarias = [
        "pheromone_mean",
        "pheromone_max",
        "pheromone_concentration",
    ]

    if all(columna in datos_aco.columns for columna in columnas_feromonas_necesarias):
        plt.figure(figsize=(10, 6))

        plt.plot(
            datos_aco["episode"],
            datos_aco["pheromone_mean"],
            label="Feromona media",
            linewidth=2,
        )

        plt.plot(
            datos_aco["episode"],
            datos_aco["pheromone_max"],
            label="Feromona máxima",
            linewidth=2,
        )

        plt.plot(
            datos_aco["episode"],
            datos_aco["pheromone_concentration"],
            label="Concentración",
            linewidth=2,
        )

        plt.xlabel("Episodio")
        plt.ylabel("Valor")
        plt.title("Diagnósticos internos ACO")
        plt.legend()
        plt.grid(True, alpha=0.3)

        ruta_figura_feromonas = os.path.join(
            CARPETA_FIGURAS,
            "quick_check_pheromones.png"
        )

        plt.savefig(ruta_figura_feromonas, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Figura guardada en: {ruta_figura_feromonas}")



    print()
    print("Comprobaciones:")

    print(f"Episodios baseline: {len(datos_baseline)}")
    print(f"Episodios ACO: {len(datos_aco)}")

    retorno_final_baseline = datos_baseline["return"].tail(10).mean()
    retorno_final_aco = datos_aco["return"].tail(10).mean()

    print(f"Retorno medio final baseline últimos 10: {retorno_final_baseline:.2f}")
    print(f"Retorno medio final ACO últimos 10: {retorno_final_aco:.2f}")

    if "guided_samples" in datos_aco.columns and "random_samples" in datos_aco.columns:
        print(f"Muestras guiadas ACO finales: {datos_aco['guided_samples'].iloc[-1]}")
        print(f"Muestras aleatorias ACO finales: {datos_aco['random_samples'].iloc[-1]}")

    if "pheromone_mean" in datos_aco.columns:
        print(f"Feromona media final: {datos_aco['pheromone_mean'].iloc[-1]:.4f}")

    if "pheromone_max" in datos_aco.columns:
        print(f"Feromona máxima final: {datos_aco['pheromone_max'].iloc[-1]:.4f}")

    print()
    print("PASO 6 completado si las figuras se han generado sin errores.")


if __name__ == "__main__":
    main()