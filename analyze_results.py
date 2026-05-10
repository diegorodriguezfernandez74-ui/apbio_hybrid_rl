import os
import glob
import math
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu



CARPETA_BASELINE = "logs/final/baseline"
CARPETA_ACO = "logs/final/aco"
CARPETA_ACO_SIN_EVAPORACION = "logs/final/aco_no_evap"
CARPETA_BARRIDOS = "logs/sweeps"

CARPETA_RESULTADOS = "results"
CARPETA_TABLAS = os.path.join(CARPETA_RESULTADOS, "tables")

RETORNO_OBJETIVO = -100.0


VENTANA_MOVIL = 10




def crear_carpetas():
    os.makedirs(CARPETA_TABLAS, exist_ok=True)


def cargar_grupo(carpeta_logs, nombre_grupo):
  
    patron = os.path.join(carpeta_logs, "*.csv")
    archivos = sorted(glob.glob(patron))

    if not archivos:
        raise FileNotFoundError(f"No se encontraron CSV en: {carpeta_logs}")

    tablas = []

    for ruta in archivos:
        datos = pd.read_csv(ruta)
        nombre_archivo = os.path.basename(ruta)


        semilla = None
        partes_nombre = nombre_archivo.replace(".csv", "").split("_")

        for parte in partes_nombre:
            if parte.isdigit():
                semilla = int(parte)

        if semilla is None:
            semilla = len(tablas)

        datos["seed"] = semilla
        datos["group"] = nombre_grupo
        datos["source_file"] = nombre_archivo

        tablas.append(datos)

    return pd.concat(tablas, ignore_index=True)


def media_movil(valores, ventana=10):
    return pd.Series(valores).rolling(
        window=ventana,
        min_periods=1
    ).mean().to_numpy()


def desviacion_movil(valores, ventana=10):
    return pd.Series(valores).rolling(
        window=ventana,
        min_periods=2
    ).std().fillna(0).to_numpy()


def pasos_hasta_objetivo(datos_semilla, retorno_objetivo=RETORNO_OBJETIVO, ventana=VENTANA_MOVIL):
   
    retorno_suavizado = media_movil(
        datos_semilla["return"].values,
        ventana=ventana
    )

    indices_alcanzados = np.where(retorno_suavizado >= retorno_objetivo)[0]

    if len(indices_alcanzados) == 0:
        return np.nan

    primer_indice = indices_alcanzados[0]

    return float(datos_semilla.iloc[primer_indice]["total_steps"])


def puntuacion_convergencia(datos_semilla):
 
    num_episodios = len(datos_semilla)
    ultimos_n = max(1, int(math.ceil(0.10 * num_episodios)))

    return float(datos_semilla["return"].tail(ultimos_n).mean())


def estabilidad_final(datos_semilla, ventana=VENTANA_MOVIL):
 
    retornos = datos_semilla["return"].values
    desviaciones = desviacion_movil(retornos, ventana=ventana)

    num_valores = len(desviaciones)
    ultimos_n = max(1, int(math.ceil(0.10 * num_valores)))

    return float(np.mean(desviaciones[-ultimos_n:]))


def retorno_final(datos_semilla):
  
    ultimos_n = min(10, len(datos_semilla))

    return float(datos_semilla["return"].tail(ultimos_n).mean())


def resumir_grupo(datos_grupo, retorno_objetivo=RETORNO_OBJETIVO):
    
    registros = []

    for semilla, datos_semilla in datos_grupo.groupby("seed"):
        datos_semilla = datos_semilla.sort_values("episode")

        registro = {
            "group": datos_semilla["group"].iloc[0],
            "seed": semilla,
            "episodes": len(datos_semilla),
            "final_return_last10": retorno_final(datos_semilla),
            "convergence_final_10pct": puntuacion_convergencia(datos_semilla),
            "sample_efficiency_steps": pasos_hasta_objetivo(
                datos_semilla,
                retorno_objetivo=retorno_objetivo
            ),
            "stability_moving_std": estabilidad_final(datos_semilla),
            "total_training_time": float(datos_semilla["time"].iloc[-1])
            if "time" in datos_semilla.columns
            else np.nan,
        }

        columnas_aco = [
            "pheromone_mean",
            "pheromone_max",
            "pheromone_concentration",
            "guided_samples",
            "random_samples",
            "aco_time_total",
            "evaporation_count",
            "deposit_count",
        ]

        for columna in columnas_aco:
            if columna in datos_semilla.columns:
                registro[columna + "_final"] = float(datos_semilla[columna].iloc[-1])

        registros.append(registro)

    return pd.DataFrame(registros)


def resumen_agregado(resumen_semillas):
 
    columnas_numericas = resumen_semillas.select_dtypes(include=[np.number]).columns
    columnas_numericas = [
        columna for columna in columnas_numericas
        if columna != "seed"
    ]

    registros = []

    for grupo, datos_grupo in resumen_semillas.groupby("group"):
        registro = {"group": grupo}

        for columna in columnas_numericas:
            registro[columna + "_mean"] = datos_grupo[columna].mean()
            registro[columna + "_std"] = datos_grupo[columna].std(ddof=1)

        registros.append(registro)

    return pd.DataFrame(registros)


def mejora_relativa(valores_hibrido, valores_baseline):
   
    media_hibrido = np.mean(valores_hibrido)
    media_baseline = np.mean(valores_baseline)

    return float(
        (media_hibrido - media_baseline) / (abs(media_baseline) + 1e-8)
    )


def comparar_estadisticamente(
    resumen_semillas,
    grupo_a,
    grupo_b,
    metrica="convergence_final_10pct"
):
  
    valores_a = resumen_semillas[
        resumen_semillas["group"] == grupo_a
    ][metrica].dropna().values

    valores_b = resumen_semillas[
        resumen_semillas["group"] == grupo_b
    ][metrica].dropna().values

    if len(valores_a) < 2 or len(valores_b) < 2:
        return {
            "comparison": f"{grupo_a} vs {grupo_b}",
            "metric": metrica,
            "mean_a": np.mean(valores_a) if len(valores_a) else np.nan,
            "mean_b": np.mean(valores_b) if len(valores_b) else np.nan,
            "delta_relative_a_over_b": np.nan,
            "welch_t_pvalue": np.nan,
            "mannwhitney_pvalue": np.nan,
            "note": "No hay suficientes datos."
        }

    delta = mejora_relativa(valores_a, valores_b)

    test_welch = ttest_ind(valores_a, valores_b, equal_var=False)
    test_mannwhitney = mannwhitneyu(
        valores_a,
        valores_b,
        alternative="two-sided"
    )

    return {
        "comparison": f"{grupo_a} vs {grupo_b}",
        "metric": metrica,
        "mean_a": float(np.mean(valores_a)),
        "std_a": float(np.std(valores_a, ddof=1)),
        "mean_b": float(np.mean(valores_b)),
        "std_b": float(np.std(valores_b, ddof=1)),
        "delta_relative_a_over_b": delta,
        "welch_t_pvalue": float(test_welch.pvalue),
        "mannwhitney_pvalue": float(test_mannwhitney.pvalue),
        "note": ""
    }




def analizar_experimentos_principales():
 
    datos_baseline = cargar_grupo(CARPETA_BASELINE, "baseline")
    datos_aco = cargar_grupo(CARPETA_ACO, "aco")
    datos_sin_evaporacion = cargar_grupo(
        CARPETA_ACO_SIN_EVAPORACION,
        "aco_no_evap"
    )

    todos_datos = pd.concat(
        [datos_baseline, datos_aco, datos_sin_evaporacion],
        ignore_index=True
    )

    resumen_semillas = pd.concat(
        [
            resumir_grupo(datos_baseline),
            resumir_grupo(datos_aco),
            resumir_grupo(datos_sin_evaporacion),
        ],
        ignore_index=True
    )

    resumen_total = resumen_agregado(resumen_semillas)

    tests = pd.DataFrame(
        [
            comparar_estadisticamente(resumen_semillas, "aco", "baseline"),
            comparar_estadisticamente(resumen_semillas, "aco", "aco_no_evap"),
            comparar_estadisticamente(resumen_semillas, "aco_no_evap", "baseline"),
        ]
    )

    ruta_resumen_semillas = os.path.join(
        CARPETA_TABLAS,
        "main_seed_summary.csv"
    )

    ruta_resumen_total = os.path.join(
        CARPETA_TABLAS,
        "main_aggregate_summary.csv"
    )

    ruta_tests = os.path.join(
        CARPETA_TABLAS,
        "main_statistical_tests.csv"
    )

    resumen_semillas.to_csv(ruta_resumen_semillas, index=False)
    resumen_total.to_csv(ruta_resumen_total, index=False)
    tests.to_csv(ruta_tests, index=False)

    print("=" * 70)
    print("RESULTADOS PRINCIPALES")
    print("=" * 70)

    print("\nResumen por semilla:")
    print(resumen_semillas)

    print("\nResumen agregado:")
    print(resumen_total)

    print("\nTests estadísticos:")
    print(tests)

    print("\nArchivos guardados:")
    print(ruta_resumen_semillas)
    print(ruta_resumen_total)
    print(ruta_tests)

    return todos_datos, resumen_semillas, resumen_total, tests




def analizar_barridos():

    if not os.path.exists(CARPETA_BARRIDOS):
        print("\nNo existe logs/sweeps. Se omite análisis de barridos.")
        return None, None

    carpetas_barrido = sorted(
        [
            carpeta for carpeta in glob.glob(os.path.join(CARPETA_BARRIDOS, "*"))
            if os.path.isdir(carpeta)
        ]
    )

    if not carpetas_barrido:
        print("\nNo hay carpetas de barridos. Se omite análisis de barridos.")
        return None, None

    resumenes_semilla = []

    for carpeta in carpetas_barrido:
        nombre_configuracion = os.path.basename(carpeta)

        try:
            datos_configuracion = cargar_grupo(carpeta, nombre_configuracion)
        except FileNotFoundError:
            continue

        resumen = resumir_grupo(datos_configuracion)
        resumen["config"] = nombre_configuracion

        resumenes_semilla.append(resumen)

    if not resumenes_semilla:
        print("\nNo se pudieron cargar barridos.")
        return None, None

    resumen_barridos_semilla = pd.concat(
        resumenes_semilla,
        ignore_index=True
    )

    registros = []

    for configuracion, datos_configuracion in resumen_barridos_semilla.groupby("config"):
        registro = {
            "config": configuracion,
            "n_seeds": datos_configuracion["seed"].nunique(),
            "final_return_last10_mean": datos_configuracion["final_return_last10"].mean(),
            "final_return_last10_std": datos_configuracion["final_return_last10"].std(ddof=1),
            "convergence_final_10pct_mean": datos_configuracion["convergence_final_10pct"].mean(),
            "convergence_final_10pct_std": datos_configuracion["convergence_final_10pct"].std(ddof=1),
            "sample_efficiency_steps_mean": datos_configuracion["sample_efficiency_steps"].mean(),
            "sample_efficiency_steps_std": datos_configuracion["sample_efficiency_steps"].std(ddof=1),
            "stability_moving_std_mean": datos_configuracion["stability_moving_std"].mean(),
            "stability_moving_std_std": datos_configuracion["stability_moving_std"].std(ddof=1),
        }

        registros.append(registro)

    resumen_barridos_total = pd.DataFrame(registros)

    ruta_barridos_semilla = os.path.join(
        CARPETA_TABLAS,
        "sweep_seed_summary.csv"
    )

    ruta_barridos_total = os.path.join(
        CARPETA_TABLAS,
        "sweep_aggregate_summary.csv"
    )

    resumen_barridos_semilla.to_csv(ruta_barridos_semilla, index=False)
    resumen_barridos_total.to_csv(ruta_barridos_total, index=False)

    print("\n" + "=" * 70)
    print("RESULTADOS DE BARRIDOS")
    print("=" * 70)

    print("\nResumen agregado de barridos:")
    print(resumen_barridos_total)

    print("\nArchivos guardados:")
    print(ruta_barridos_semilla)
    print(ruta_barridos_total)

    return resumen_barridos_semilla, resumen_barridos_total



def main():
    crear_carpetas()

    print("PASO 10: Análisis de métricas y estadística")
    print(f"Target return usado para eficiencia muestral: {RETORNO_OBJETIVO}")
    print(f"Ventana de suavizado/estabilidad: {VENTANA_MOVIL}")
    print()

    analizar_experimentos_principales()
    analizar_barridos()

    print("\n" + "=" * 70)
    print("PASO 10 TERMINADO")
    print("=" * 70)
    print("Revisa los CSV dentro de results/tables/")


if __name__ == "__main__":
    main()