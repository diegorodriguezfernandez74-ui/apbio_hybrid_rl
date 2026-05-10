## Título 

DQN con replay guiado por feromonas ACO en Acrobot-v1.

## Pregunta de investigación

¿Puede un mecanismo de feromonas inspirado en Ant Colony Optimization mejorar la eficiencia muestral y la estabilidad de un agente DQN frente a un replay buffer aleatorio estándar en Acrobot-v1?

## Prueba de validez del híbrido

1. Si se elimina el componente ACO, el sistema cambia claramente: pasa de un replay buffer guiado por feromonas a un replay buffer aleatorio estándar.

2. El módulo ACO tiene dinámica adaptativa: las feromonas estado-acción se actualizan durante el entrenamiento mediante depósito y evaporación. Por tanto, su estado interno cambia a medida que el agente aprende.

3. El flujo de datos puede dibujarse de forma precisa: entorno → transición → replay buffer → módulo ACO de feromonas → selección de batch híbrido → actualización DQN.

## Entorno

El entorno elegido es Acrobot-v1 de Gymnasium. Se trata de un entorno de control con observaciones continuas de dimensión 6 y un espacio de acciones discreto de tamaño 3. El objetivo del agente es aprender una secuencia de acciones que permita balancear el sistema hasta alcanzar la condición de éxito.

Es un entorno adecuado porque es interactivo, no trivial y permite usar DQN al tener acciones discretas. Además, como el aprendizaje depende de reutilizar experiencias pasadas de forma eficiente, se puede justificar el uso de un replay buffer guiado por feromonas para reforzar transiciones útiles durante el entrenamiento.

## Algoritmo RL

El algoritmo de aprendizaje por refuerzo elegido es Deep Q-Network, DQN. Se selecciona DQN porque el entorno Acrobot-v1 tiene un espacio de acciones discreto de tamaño 3 y un espacio de observaciones continuo de dimensión 6.

DQN permite aproximar la función Q(s,a) mediante una red neuronal. Para estabilizar el aprendizaje se utilizarán replay buffer, target network y política epsilon-greedy. La red recibirá como entrada el estado del entorno y devolverá un valor Q para cada una de las tres acciones posibles.

## Componente bioinspirado

El componente bioinspirado elegido es un mecanismo inspirado en Ant Colony Optimization, ACO, perteneciente a la familia de inteligencia colectiva o enjambre.

En ACO, las hormigas depositan feromonas en caminos prometedores y esas feromonas influyen en las decisiones futuras. En este proyecto, la idea se adapta al replay buffer de DQN: las transiciones almacenadas se asociarán a valores de feromona que indican su utilidad o interés para el aprendizaje.

Las feromonas se actualizarán durante el entrenamiento mediante dos procesos:

1. Evaporación: reduce progresivamente las feromonas antiguas.
2. Depósito: refuerza transiciones útiles, por ejemplo usando el error TD o la recompensa obtenida.

## Punto de acoplamiento

El acoplamiento se realiza en la memoria de experiencia del DQN, es decir, en el replay buffer.

En un DQN estándar, las experiencias se muestrean de forma aleatoria. En el sistema híbrido, el batch de entrenamiento se formará combinando:

1. Experiencias aleatorias del replay buffer.
2. Experiencias seleccionadas con mayor probabilidad según su nivel de feromona.

De esta forma, el módulo ACO no funciona como un algoritmo separado, sino que afecta directamente a qué experiencias utiliza DQN para actualizar su red neuronal.

El flujo será:

1. El agente interactúa con Acrobot-v1.
2. Se guarda cada transición: estado, acción, recompensa, siguiente estado y done.
3. El módulo ACO asigna o actualiza feromonas asociadas a la transición.
4. Al entrenar, el replay buffer selecciona parte del batch usando las feromonas.
5. El DQN actualiza sus valores Q usando ese batch híbrido.
6. El error TD puede retroalimentar el depósito de feromonas.

## Baseline

La baseline será un DQN estándar con replay buffer aleatorio, target network y política epsilon-greedy.

Esta baseline servirá para comprobar si el replay guiado por feromonas aporta una mejora real respecto al entrenamiento habitual de DQN.

## Sistema híbrido

El sistema híbrido será DQN + ACO Pheromone Replay Buffer.

La diferencia principal respecto a la baseline será el mecanismo de selección de experiencias para el entrenamiento. En vez de usar únicamente muestreo aleatorio, el sistema híbrido usará feromonas para priorizar parte de las experiencias almacenadas.

## Ablación

Se compararán las siguientes variantes:

1. DQN estándar con replay aleatorio.
2. DQN + ACO Pheromone Replay.
3. DQN + ACO sin evaporación.
4. Opcionalmente, DQN + ACO sin depósito basado en error TD.

La comparación principal será entre DQN estándar y DQN + ACO Pheromone Replay.

La variante sin evaporación servirá para comprobar si el mecanismo de olvido propio de ACO es importante. Si las feromonas no se evaporan, el sistema podría quedarse demasiado fijado en experiencias antiguas y perder capacidad de adaptación.

Todas las variantes se ejecutarán con las mismas semillas: 0, 1, 2, 3 y 4.

## Métricas

Se registrarán las siguientes métricas principales de aprendizaje por refuerzo:

- retorno por episodio;
- curva de aprendizaje con media ± desviación estándar;
- eficiencia muestral;
- retorno medio en el 10% final;
- estabilidad mediante desviación estándar móvil;
- tiempo total de entrenamiento;
- coste adicional del módulo ACO.

Además, se registrarán diagnósticos internos del componente bioinspirado:

- feromona media;
- feromona máxima;
- concentración de feromonas;
- número de muestras seleccionadas por ACO;
- porcentaje del batch guiado por feromonas;
- evaporación acumulada;
- tiempo dedicado al módulo ACO.

Para la comparación entre baseline e híbrido se calculará la mejora relativa:

Δ = (R_híbrido - R_baseline) / |R_baseline|

También se aplicará un test estadístico, como t de Welch o U de Mann-Whitney, sobre los resultados finales de las cinco semillas.

## Barridos de hiperparámetros

Se barrerá un hiperparámetro de RL, uno bioinspirado y uno estructural:

- RL: learning rate ∈ {1e-4, 5e-4, 1e-3}.
- Bioinspirado: tasa de evaporación de feromonas ρ ∈ {0.05, 0.2, 0.5}.
- Estructural: tamaño de la red DQN hidden_size ∈ {64, 128}.

Además, si el tiempo lo permite, se podrá analizar el porcentaje del batch guiado por ACO:

- batch guiado por ACO ∈ {25%, 50%, 75%}.

## Registros experimentales

Se guardará un archivo CSV por cada semilla y configuración experimental.

Cada CSV incluirá, como mínimo:

- episodio;
- retorno;
- pasos totales;
- epsilon;
- loss;
- valor Q medio;
- tiempo de entrenamiento;
- feromona media;
- feromona máxima;
- concentración de feromonas;
- número de muestras guiadas por ACO;
- tiempo dedicado al módulo ACO.

Estos registros permitirán regenerar todas las figuras desde los logs.

## Justificación

Acrobot-v1 requiere aprender una secuencia de acciones adecuada para alcanzar el objetivo. DQN aprende reutilizando experiencias pasadas mediante un replay buffer, pero el muestreo aleatorio puede no seleccionar siempre las transiciones más informativas.

El componente ACO introduce una memoria colectiva inspirada en feromonas. Las transiciones útiles reciben más feromona y tienen más probabilidad de ser reutilizadas durante el entrenamiento. Al mismo tiempo, la evaporación evita que el sistema dependa indefinidamente de experiencias antiguas.

Por tanto, el módulo bioinspirado no es decorativo: modifica directamente qué experiencias usa el agente para aprender. Si se elimina, el sistema vuelve a ser un DQN estándar con replay aleatorio. Esto permite comparar de forma clara el sistema híbrido frente a una baseline RL simple.