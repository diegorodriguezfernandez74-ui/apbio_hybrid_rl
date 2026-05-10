import gymnasium as gym


# Creamos el entorno Acrobot-v1 en modo visual.
# render_mode="human" abre una ventana para ver el movimiento.
entorno = gym.make("Acrobot-v1", render_mode="human")

# Reiniciamos el entorno con una semilla fija.
observacion, info = entorno.reset(seed=0)

# Ejecutamos 500 pasos aleatorios para ver cómo se mueve Acrobot.
for paso in range(500):

    # Elegimos una acción aleatoria.
    accion = entorno.action_space.sample()

    # Ejecutamos la acción en el entorno.
    observacion, recompensa, terminado, truncado, info = entorno.step(accion)

    # Si el episodio termina o llega al límite, reiniciamos el entorno.
    if terminado or truncado:
        observacion, info = entorno.reset()

# Cerramos el entorno y la ventana.
entorno.close()