import gymnasium as gym


# Creamos el entorno Acrobot-v1.
entorno = gym.make("Acrobot-v1")

# Reiniciamos el entorno con una semilla fija para que sea reproducible.
observacion, info = entorno.reset(seed=0)

# Mostramos la primera observación que devuelve el entorno.
print("Observación inicial:", observacion)

# Mostramos el espacio de observaciones.
# En Acrobot-v1 es un vector continuo de 6 valores.
print("Tamaño del estado:", entorno.observation_space)

# Mostramos el espacio de acciones.
# En Acrobot-v1 hay 3 acciones discretas.
print("Acciones:", entorno.action_space)

# Variable para acumular la recompensa total de estos pasos de prueba.
recompensa_total = 0

# Ejecutamos 10 pasos aleatorios en el entorno.
for paso in range(10):

    # Elegimos una acción aleatoria.
    accion = entorno.action_space.sample()

    # Ejecutamos la acción en el entorno.
    observacion, recompensa, terminado, truncado, info = entorno.step(accion)

    # Sumamos la recompensa obtenida.
    recompensa_total += recompensa

    # Mostramos qué acción se tomó y qué recompensa dio.
    print(f"Paso {paso + 1}: acción={accion}, recompensa={recompensa}")

    # Si el episodio termina antes de los 10 pasos, salimos del bucle.
    if terminado or truncado:
        break

# Cerramos el entorno.
entorno.close()

# Mostramos la recompensa total acumulada.
print("Recompensa total:", recompensa_total)