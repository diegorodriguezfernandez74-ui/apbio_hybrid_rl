# DQN con replay guiado por feromonas ACO en Acrobot-v1

Este proyecto implementa un sistema híbrido de aprendizaje por refuerzo que combina **Deep Q-Network (DQN)** con un componente bioinspirado basado en **Ant Colony Optimization (ACO)**.

La idea principal del trabajo es modificar el replay buffer del DQN. En un DQN estándar, las experiencias se guardan y después se reutilizan de forma aleatoria durante el entrenamiento. En este proyecto, una parte del batch se sigue seleccionando aleatoriamente, pero otra parte se selecciona usando feromonas ACO asociadas a pares estado-acción.

El objetivo es estudiar si este replay buffer guiado por feromonas puede mejorar la eficiencia muestral y la estabilidad de un agente DQN frente a un DQN estándar con replay aleatorio en el entorno `Acrobot-v1`.

---

## 1. Qué hace el proyecto

El proyecto compara tres variantes:

1. **DQN baseline**  
   Es el DQN estándar. Utiliza replay buffer aleatorio, target network y política epsilon-greedy.

2. **DQN + ACO Pheromone Replay**  
   Es el sistema híbrido propuesto. El replay buffer combina muestras aleatorias con muestras guiadas por feromonas.

3. **DQN + ACO sin evaporación**  
   Es una ablación del sistema híbrido. Se desactiva la evaporación de feromonas usando `rho = 0.0`.

Además, se realizan barridos de hiperparámetros para estudiar la sensibilidad del sistema:

- `learning_rate`, como hiperparámetro del algoritmo de RL;
- `rho`, como hiperparámetro bioinspirado de evaporación;
- `hidden_size`, como hiperparámetro estructural de la red DQN.

---

## 2. Idea del sistema híbrido

En el sistema híbrido, cada transición almacenada en el replay buffer se asocia a una clave de feromona:

```text
bucket_estado + acción
```

Como `Acrobot-v1` tiene estados continuos, primero se discretiza el estado en buckets. Después, cada par estado-discretizado/acción tiene una cantidad de feromona asociada.

El flujo general del sistema es:

```text
Acrobot-v1
↓
DQN selecciona una acción
↓
Se guarda la transición en el replay buffer
↓
ACO asigna una feromona al par estado-acción
↓
El batch combina muestras aleatorias y muestras guiadas por feromonas
↓
DQN calcula la pérdida y el error TD
↓
El error TD deposita feromona sobre las experiencias usadas
↓
Las feromonas se evaporan periódicamente
```

De esta forma, ACO no se usa como un módulo separado, sino que modifica directamente qué experiencias utiliza el DQN para aprender.

---

## 3. Instalación

Se recomienda utilizar un entorno virtual de Python.

Desde PowerShell, dentro de la carpeta del proyecto:

```powershell
python -m venv .venv
```

Activar el entorno virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar dependencias:

```powershell
pip install -r requirements.txt
```

El archivo `requirements.txt` contiene las versiones usadas durante el desarrollo. Incluye más paquetes de los estrictamente necesarios porque procede del entorno virtual completo, pero las librerías principales del proyecto son:

```text
gymnasium
numpy
pandas
matplotlib
scipy
torch
pygame
```

No es necesario subir la carpeta `.venv` al repositorio.

---

## 4. Estructura del proyecto

La estructura principal del proyecto es:

```text
apbio_hybrid_rl/
│
├── README.md
├── requirements.txt
├── diseño.md
│
├── train_dqn_baseline.py
├── train_dqn_aco.py
│
├── run_experiments.py
├── run_ablation.py
├── run_sweeps.py
│
├── analyze_results.py
├── plot_results.py
├── make_architecture_diagram.py
│
├── quick_check.py
├── test_acrobot.py
├── test_aco_replay.py
├── render_acrobot.py
│
├── informe_apbio_dqn_aco.tex
├── informe_apbio_dqn_aco.pdf
│
├── logs/
├── results/
└── figures/
```

### Descripción de los archivos principales

- `train_dqn_baseline.py`  
  Entrena una ejecución individual del DQN estándar con replay aleatorio.

- `train_dqn_aco.py`  
  Entrena una ejecución individual del sistema híbrido DQN + ACO.

- `run_experiments.py`  
  Ejecuta los experimentos principales con cinco semillas: DQN baseline y DQN + ACO.

- `run_ablation.py`  
  Ejecuta la ablación DQN + ACO sin evaporación de feromonas.

- `run_sweeps.py`  
  Ejecuta los barridos de hiperparámetros para `learning_rate`, `rho` y `hidden_size`.

- `analyze_results.py`  
  Calcula métricas finales, medias, desviaciones típicas, mejora relativa y tests estadísticos.

- `plot_results.py`  
  Genera las figuras finales a partir de los logs.

- `make_architecture_diagram.py`  
  Genera programáticamente el diagrama de arquitectura del sistema híbrido.

- `test_acrobot.py`  
  Comprueba que el entorno `Acrobot-v1` funciona correctamente.

- `test_aco_replay.py`  
  Prueba el replay buffer ACO de forma aislada.

- `render_acrobot.py`  
  Permite visualizar el entorno `Acrobot-v1` con acciones aleatorias.

- `informe_apbio_dqn_aco.tex` y `informe_apbio_dqn_aco.pdf`  
  Informe final en LaTeX y PDF.

---

## 5. Cómo ejecutar el proyecto

Desde la carpeta del proyecto:

```powershell
cd C:\Users\ASUS\Desktop\apbio_hybrid_rl
.\.venv\Scripts\Activate.ps1
```

### Pruebas rápidas opcionales

Estas pruebas no son necesarias para reproducir los resultados finales, pero sirven para comprobar que las partes principales funcionan.

Probar el entorno:

```powershell
python test_acrobot.py
```

Visualizar el entorno:

```powershell
python render_acrobot.py
```

Probar el replay buffer ACO:

```powershell
python test_aco_replay.py
```

---

## 6. Reproducción de los experimentos

Para reproducir los resultados finales, ejecutar los scripts en este orden:

```powershell
python run_experiments.py
```

Después:

```powershell
python run_ablation.py
```

Después:

```powershell
python run_sweeps.py
```

Cuando terminen los entrenamientos, calcular las métricas:

```powershell
python analyze_results.py
```

Y finalmente generar las figuras:

```powershell
python plot_results.py
```

Orden completo:

```text
1. run_experiments.py
2. run_ablation.py
3. run_sweeps.py
4. analyze_results.py
5. plot_results.py
```

---

## 7. Configuración experimental

Los experimentos usan cinco semillas independientes:

```text
0, 1, 2, 3, 4
```

La configuración principal es:

```text
Entorno: Acrobot-v1
Algoritmo RL: DQN
Componente bioinspirado: ACO Pheromone Replay
hidden_size = 128
learning_rate = 1e-3
gamma = 0.99
batch_size = 64
rho = 0.2
guided_fraction = 0.5
alpha = 1.0
n_bins = 6
```

La ablación utiliza la misma configuración, pero desactiva la evaporación:

```text
rho = 0.0
```

Los barridos de hiperparámetros son:

```text
learning_rate ∈ {1e-4, 5e-4, 1e-3}
rho ∈ {0.05, 0.2, 0.5}
hidden_size ∈ {64, 128}
```

El presupuesto final de episodios fue:

```text
Experimentos principales: 100 episodios por ejecución
Ablación: 100 episodios por ejecución
Barridos de hiperparámetros: 15 episodios por ejecución
```

Los barridos se ejecutan con menos episodios porque requieren muchas más ejecuciones independientes. En total, el barrido completo incluye 40 ejecuciones.

Tiempo aproximado de ejecución en el equipo utilizado:

```text
run_experiments.py: 41.16 minutos
run_ablation.py: 33.49 minutos
run_sweeps.py: 24.12 minutos

Tiempo total aproximado: 98.77 minutos
```

---

## 8. Dónde se guardan los resultados

Los logs de entrenamiento se guardan en:

```text
logs/
```

Subcarpetas principales:

```text
logs/final/baseline/
logs/final/aco/
logs/final/aco_no_evap/
logs/sweeps/
```

Los experimentos principales se guardan en:

```text
logs/final/baseline/
logs/final/aco/
```

La ablación se guarda en:

```text
logs/final/aco_no_evap/
```

Los barridos de hiperparámetros se guardan en:

```text
logs/sweeps/
```

Cada ejecución genera un archivo CSV por semilla. Por ejemplo:

```text
baseline_seed_0.csv
baseline_seed_1.csv
aco_seed_0.csv
aco_seed_1.csv
```

---

## 9. Tablas de resultados

Después de ejecutar:

```powershell
python analyze_results.py
```

se generan tablas en:

```text
results/tables/
```

Archivos principales:

```text
main_seed_summary.csv
main_aggregate_summary.csv
main_statistical_tests.csv
sweep_seed_summary.csv
sweep_aggregate_summary.csv
```

Contenido de las tablas:

- `main_seed_summary.csv`: métricas por semilla.
- `main_aggregate_summary.csv`: medias y desviaciones típicas por grupo.
- `main_statistical_tests.csv`: tests estadísticos entre métodos.
- `sweep_seed_summary.csv`: métricas por semilla de los barridos.
- `sweep_aggregate_summary.csv`: resumen agregado de los barridos.

---

## 10. Figuras generadas

Después de ejecutar:

```powershell
python plot_results.py
```

se generan las figuras finales en:

```text
figures/
```

Figuras principales:

```text
architecture_diagram.png
learning_curves.png
pheromone_diagnostics.png
ablation_summary.png
sweep_summary.png
```

Descripción:

- `architecture_diagram.png`: arquitectura del sistema híbrido DQN + ACO.
- `learning_curves.png`: curvas de aprendizaje de los métodos comparados.
- `pheromone_diagnostics.png`: evolución interna de las feromonas.
- `ablation_summary.png`: comparación entre baseline, ACO y ACO sin evaporación.
- `sweep_summary.png`: resumen de los barridos de hiperparámetros.

Si falta el diagrama de arquitectura, se puede generar con:

```powershell
python make_architecture_diagram.py
```

---

## 11. Resumen de resultados obtenidos

En la comparación principal, el DQN baseline obtuvo el mejor retorno medio final:

```text
DQN baseline: -202.26
DQN + ACO: -216.76
DQN + ACO sin evaporación: -210.36
```

Como `Acrobot-v1` utiliza recompensas negativas, un valor más cercano a cero indica mejor rendimiento. Por tanto, en esta ejecución el DQN baseline obtuvo el mejor resultado medio final.

Los tests estadísticos no mostraron diferencias significativas entre los métodos. En la comparación entre ACO y baseline, el p-value del test t de Welch fue aproximadamente `0.252`, y el de Mann-Whitney fue aproximadamente `0.548`.

La ablación mostró que ACO sin evaporación obtuvo una media algo mejor que ACO normal, aunque la diferencia tampoco fue estadísticamente significativa.

Los diagnósticos internos muestran que las feromonas cambian durante el entrenamiento. Esto confirma que el módulo ACO tiene dinámica interna propia.

En los barridos de hiperparámetros, la mayoría de configuraciones quedaron cerca de `-500`, debido al bajo número de episodios por configuración. Aun así, el mejor resultado del barrido se obtuvo con:

```text
learning_rate = 5e-4
```

---

## 12. Métricas registradas

Durante el entrenamiento se registran métricas principales de aprendizaje por refuerzo:

```text
retorno por episodio
pasos por episodio
pasos totales
epsilon
loss
valor Q medio
tiempo de entrenamiento
```

Además, para el módulo ACO se registran diagnósticos internos:

```text
error TD medio
feromona media
feromona máxima
feromona mínima
concentración de feromonas
muestras guiadas por ACO
muestras aleatorias
número de depósitos
número de evaporaciones
número de entradas de feromona
tiempo total dedicado a ACO
```

Estas métricas permiten comprobar que el componente bioinspirado tiene dinámica interna durante el entrenamiento.

---

## 13. Informe

El informe final está incluido en:

```text
informe_apbio_dqn_aco.tex
informe_apbio_dqn_aco.pdf
```

También se conserva `main.tex` y `main.pdf` como archivos de compilación.

Para compilar el informe en local:

```powershell
pdflatex main.tex
pdflatex main.tex
```

---

## 14. Limpieza de resultados

Para borrar resultados generados y repetir los experimentos desde cero:

```powershell
Remove-Item -Recurse -Force logs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force results -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force figures -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
```

No se debe borrar la carpeta `.venv` si se quiere conservar el entorno virtual local. Sin embargo, `.venv` no debe subirse al repositorio.

Para borrar solo los barridos y las salidas derivadas de análisis y figuras:

```powershell
Remove-Item -Recurse -Force logs/sweeps -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force results -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force figures -ErrorAction SilentlyContinue
```

---

## 15. Reproducibilidad

El proyecto utiliza semillas explícitas para facilitar la reproducibilidad:

```text
0, 1, 2, 3, 4
```

Cada ejecución guarda un CSV independiente por semilla. A partir de esos CSV se pueden regenerar las tablas y figuras finales con:

```powershell
python analyze_results.py
python plot_results.py
```

---

## 16. Resumen final

Este proyecto implementa una integración funcional entre aprendizaje por refuerzo y un mecanismo bioinspirado de inteligencia colectiva.

El agente DQN aprende en `Acrobot-v1`, mientras que el módulo ACO modifica el replay buffer mediante feromonas, depósito y evaporación. La comparación con la baseline, la ablación sin evaporación y los barridos de hiperparámetros permite analizar si el replay guiado por feromonas aporta ventajas frente al replay aleatorio estándar.

En los resultados obtenidos, el DQN baseline fue el método con mejor rendimiento medio final. Sin embargo, el módulo ACO sí modifica directamente el proceso de aprendizaje, ya que influye en las experiencias utilizadas para actualizar la red DQN y presenta una dinámica interna observable mediante sus métricas de feromonas.
