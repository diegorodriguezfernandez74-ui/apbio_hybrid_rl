import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt




CARPETA_BASELINE = "logs/final/baseline"
CARPETA_ACO = "logs/final/aco"
CARPETA_ACO_SIN_EVAPORACION = "logs/final/aco_no_evap"

CARPETA_RESULTADOS = "results"
CARPETA_TABLAS = os.path.join(CARPETA_RESULTADOS, "tables")

CARPETA_FIGURAS = "figures"

VENTANA_SUAVIZADO = 10




def crear_carpetas():
    os.makedirs(CARPETA_FIGURAS, exist_ok=True)


def extraer_semilla_desde_nombre(nombre_archivo):
   
    partes = nombre_archivo.replace(".csv", "").split("_")

    for parte in partes:
        if parte.isdigit():
            return int(parte)

    return None


def cargar_grupo(carpeta_logs, nombre_grupo):
  
    patron = os.path.join(carpeta_logs, "*.csv")
    archivos = sorted(glob.glob(patron))

    if not archivos:
        raise FileNotFoundError(f"No se encontraron CSV en: {carpeta_logs}")

    tablas = []

    for ruta in archivos:
        datos = pd.read_csv(ruta)
        nombre_archivo = os.path.basename(ruta)

        semilla = extraer_semilla_desde_nombre(nombre_archivo)
        if semilla is None:
            semilla = len(tablas)

        datos["seed"] = semilla
        datos["group"] = nombre_grupo
        datos["source_file"] = nombre_archivo

        tablas.append(datos)

    return pd.concat(tablas, ignore_index=True)


def media_movil(serie, ventana=10):
    return serie.rolling(window=ventana, min_periods=1).mean()


def resumen_curva_por_grupo(datos_grupo, columna_valor="return", ventana=10):
 
    curvas = []

    for semilla, datos_semilla in datos_grupo.groupby("seed"):
        datos_semilla = datos_semilla.sort_values("episode").copy()

        datos_semilla["valor_suavizado"] = media_movil(
            datos_semilla[columna_valor],
            ventana=ventana
        )

        curvas.append(
            datos_semilla[["episode", "valor_suavizado"]].copy()
        )

    todas = pd.concat(curvas, ignore_index=True)

    resumen = (
        todas
        .groupby("episode")["valor_suavizado"]
        .agg(["mean", "std"])
        .reset_index()
    )

    resumen["std"] = resumen["std"].fillna(0.0)

    return resumen


def guardar_figura(ruta_salida):
    plt.savefig(ruta_salida, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada en: {ruta_salida}")




def plot_learning_curves():
    datos_baseline = cargar_grupo(CARPETA_BASELINE, "baseline")
    datos_aco = cargar_grupo(CARPETA_ACO, "aco")
    datos_aco_sin_evap = cargar_grupo(CARPETA_ACO_SIN_EVAPORACION, "aco_no_evap")

    resumen_baseline = resumen_curva_por_grupo(
        datos_baseline,
        columna_valor="return",
        ventana=VENTANA_SUAVIZADO
    )

    resumen_aco = resumen_curva_por_grupo(
        datos_aco,
        columna_valor="return",
        ventana=VENTANA_SUAVIZADO
    )

    resumen_aco_sin_evap = resumen_curva_por_grupo(
        datos_aco_sin_evap,
        columna_valor="return",
        ventana=VENTANA_SUAVIZADO
    )

    plt.figure(figsize=(10, 6))

    # Baseline
    plt.plot(
        resumen_baseline["episode"],
        resumen_baseline["mean"],
        label="DQN baseline",
        linewidth=2
    )
    plt.fill_between(
        resumen_baseline["episode"],
        resumen_baseline["mean"] - resumen_baseline["std"],
        resumen_baseline["mean"] + resumen_baseline["std"],
        alpha=0.2
    )

    # ACO
    plt.plot(
        resumen_aco["episode"],
        resumen_aco["mean"],
        label="DQN + ACO",
        linewidth=2
    )
    plt.fill_between(
        resumen_aco["episode"],
        resumen_aco["mean"] - resumen_aco["std"],
        resumen_aco["mean"] + resumen_aco["std"],
        alpha=0.2
    )

    # ACO sin evaporación
    plt.plot(
        resumen_aco_sin_evap["episode"],
        resumen_aco_sin_evap["mean"],
        label="DQN + ACO sin evaporación",
        linewidth=2
    )
    plt.fill_between(
        resumen_aco_sin_evap["episode"],
        resumen_aco_sin_evap["mean"] - resumen_aco_sin_evap["std"],
        resumen_aco_sin_evap["mean"] + resumen_aco_sin_evap["std"],
        alpha=0.2
    )

    plt.xlabel("Episodio")
    plt.ylabel("Retorno suavizado")
    plt.title("Curvas de aprendizaje (media ± desviación estándar)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    ruta_salida = os.path.join(CARPETA_FIGURAS, "learning_curves.png")
    guardar_figura(ruta_salida)



def plot_pheromone_diagnostics():
    datos_aco = cargar_grupo(CARPETA_ACO, "aco")

    columnas_necesarias = [
        "pheromone_mean",
        "pheromone_max",
        "pheromone_concentration",
    ]

    for columna in columnas_necesarias:
        if columna not in datos_aco.columns:
            print(f"No existe la columna {columna}. Se omite pheromone_diagnostics.")
            return

    resumen_media = resumen_curva_por_grupo(
        datos_aco,
        columna_valor="pheromone_mean",
        ventana=1
    )

    resumen_max = resumen_curva_por_grupo(
        datos_aco,
        columna_valor="pheromone_max",
        ventana=1
    )

    resumen_concentracion = resumen_curva_por_grupo(
        datos_aco,
        columna_valor="pheromone_concentration",
        ventana=1
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        resumen_media["episode"],
        resumen_media["mean"],
        label="Feromona media",
        linewidth=2
    )

    plt.plot(
        resumen_max["episode"],
        resumen_max["mean"],
        label="Feromona máxima",
        linewidth=2
    )

    plt.plot(
        resumen_concentracion["episode"],
        resumen_concentracion["mean"],
        label="Concentración de feromonas",
        linewidth=2
    )

    plt.xlabel("Episodio")
    plt.ylabel("Valor")
    plt.title("Diagnósticos internos del módulo ACO")
    plt.legend()
    plt.grid(True, alpha=0.3)

    ruta_salida = os.path.join(CARPETA_FIGURAS, "pheromone_diagnostics.png")
    guardar_figura(ruta_salida)




def plot_ablation_summary():
    ruta_tabla = os.path.join(CARPETA_TABLAS, "main_aggregate_summary.csv")

    if not os.path.exists(ruta_tabla):
        print("No existe main_aggregate_summary.csv. Ejecuta antes analyze_results.py")
        return

    tabla = pd.read_csv(ruta_tabla)

    columnas_necesarias = [
        "group",
        "final_return_last10_mean",
        "final_return_last10_std",
    ]

    for columna in columnas_necesarias:
        if columna not in tabla.columns:
            print(f"Falta la columna {columna} en main_aggregate_summary.csv")
            return

    orden = ["baseline", "aco", "aco_no_evap"]
    tabla["orden"] = tabla["group"].apply(lambda x: orden.index(x) if x in orden else 999)
    tabla = tabla.sort_values("orden")

    etiquetas = []
    for grupo in tabla["group"]:
        if grupo == "baseline":
            etiquetas.append("DQN\nbaseline")
        elif grupo == "aco":
            etiquetas.append("DQN\n+ ACO")
        elif grupo == "aco_no_evap":
            etiquetas.append("DQN + ACO\nsin evaporación")
        else:
            etiquetas.append(grupo)

    medias = tabla["final_return_last10_mean"].values
    desvios = tabla["final_return_last10_std"].fillna(0.0).values

    x = np.arange(len(etiquetas))

    plt.figure(figsize=(9, 6))
    plt.bar(x, medias, yerr=desvios, capsize=5)

    plt.xticks(x, etiquetas)
    plt.ylabel("Retorno medio final (últimos 10 episodios)")
    plt.title("Comparación principal y ablación")
    plt.grid(True, axis="y", alpha=0.3)

    ruta_salida = os.path.join(CARPETA_FIGURAS, "ablation_summary.png")
    guardar_figura(ruta_salida)




def plot_sweep_summary():
    ruta_tabla = os.path.join(CARPETA_TABLAS, "sweep_aggregate_summary.csv")

    if not os.path.exists(ruta_tabla):
        print("No existe sweep_aggregate_summary.csv. Ejecuta antes analyze_results.py")
        return

    tabla = pd.read_csv(ruta_tabla)

    columnas_necesarias = [
        "config",
        "final_return_last10_mean",
        "final_return_last10_std",
    ]

    for columna in columnas_necesarias:
        if columna not in tabla.columns:
            print(f"Falta la columna {columna} en sweep_aggregate_summary.csv")
            return

    tabla = tabla.sort_values("config").copy()

    etiquetas = tabla["config"].values
    medias = tabla["final_return_last10_mean"].values
    desvios = tabla["final_return_last10_std"].fillna(0.0).values

    x = np.arange(len(etiquetas))

    plt.figure(figsize=(12, 6))
    plt.bar(x, medias, yerr=desvios, capsize=4)

    plt.xticks(x, etiquetas, rotation=45, ha="right")
    plt.ylabel("Retorno medio final (últimos 10 episodios)")
    plt.title("Resumen de barridos de hiperparámetros")
    plt.grid(True, axis="y", alpha=0.3)

    ruta_salida = os.path.join(CARPETA_FIGURAS, "sweep_summary.png")
    guardar_figura(ruta_salida)




def main():
    crear_carpetas()

    print("=" * 70)
    print("PASO 11: Generación de figuras")
    print("=" * 70)

    try:
        plot_learning_curves()
    except Exception as e:
        print(f"Error en learning_curves: {e}")

    try:
        plot_pheromone_diagnostics()
    except Exception as e:
        print(f"Error en pheromone_diagnostics: {e}")

    try:
        plot_ablation_summary()
    except Exception as e:
        print(f"Error en ablation_summary: {e}")

    try:
        plot_sweep_summary()
    except Exception as e:
        print(f"Error en sweep_summary: {e}")

    print()
    print("=" * 70)
    print("PASO 11 TERMINADO")
    print("=" * 70)
    print(f"Revisa las figuras en: {CARPETA_FIGURAS}")


if __name__ == "__main__":
    main()