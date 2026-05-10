import os
import csv
import time
import random
from collections import deque, defaultdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim




class ACOReplayBuffer:
    

    def __init__(
        self,
        capacidad,
        limite_estado_bajo,
        limite_estado_alto,
        num_acciones,
        num_bins=6,
        feromona_inicial=1.0,
        tasa_evaporacion=0.2,
        fraccion_guiada=0.5,
        influencia_feromona=1.0,
        feromona_minima=1e-6,
        feromona_maxima=100.0
    ):
        self.memoria = deque(maxlen=capacidad)
        self.capacidad = capacidad

        self.limite_estado_bajo = np.array(limite_estado_bajo, dtype=np.float32)
        self.limite_estado_alto = np.array(limite_estado_alto, dtype=np.float32)

        self.num_bins = num_bins
        self.num_acciones = num_acciones

        self.feromona_inicial = feromona_inicial
        self.tasa_evaporacion = tasa_evaporacion
        self.fraccion_guiada = fraccion_guiada
        self.influencia_feromona = influencia_feromona

        self.feromona_minima = feromona_minima
        self.feromona_maxima = feromona_maxima

        self.feromonas = defaultdict(lambda: self.feromona_inicial)

        self.muestras_guiadas = 0
        self.muestras_aleatorias = 0
        self.num_depositos = 0
        self.num_evaporaciones = 0

    def discretizar_estado(self, estado):
       
        estado = np.array(estado, dtype=np.float32)

        estado_recortado = np.clip(
            estado,
            self.limite_estado_bajo,
            self.limite_estado_alto
        )

        proporciones = (
            estado_recortado - self.limite_estado_bajo
        ) / (
            self.limite_estado_alto - self.limite_estado_bajo + 1e-8
        )

        bins = np.floor(proporciones * self.num_bins).astype(int)
        bins = np.clip(bins, 0, self.num_bins - 1)

        return tuple(bins.tolist())

    def guardar(self, estado, accion, recompensa, siguiente_estado, terminado):
        bucket = self.discretizar_estado(estado)
        clave_feromona = (bucket, int(accion))

        transicion = {
            "state": np.array(estado, dtype=np.float32),
            "action": int(accion),
            "reward": float(recompensa),
            "next_state": np.array(siguiente_estado, dtype=np.float32),
            "done": float(terminado),
            "bucket": bucket,
            "pheromone_key": clave_feromona
        }

        self.memoria.append(transicion)

        _ = self.feromonas[clave_feromona]

    def evaporar(self):
        
        for clave in list(self.feromonas.keys()):
            self.feromonas[clave] *= (1.0 - self.tasa_evaporacion)

            self.feromonas[clave] = float(
                np.clip(
                    self.feromonas[clave],
                    self.feromona_minima,
                    self.feromona_maxima
                )
            )

        self.num_evaporaciones += 1

    def depositar(self, claves_feromona, cantidades):
       
        for clave, cantidad in zip(claves_feromona, cantidades):
            cantidad = float(abs(cantidad))

            self.feromonas[clave] += cantidad

            self.feromonas[clave] = float(
                np.clip(
                    self.feromonas[clave],
                    self.feromona_minima,
                    self.feromona_maxima
                )
            )

        self.num_depositos += 1

    def muestrear(self, tamano_batch):
        """
        Crea un batch híbrido:
        - una parte aleatoria;
        - una parte guiada por feromonas.
        """
        if len(self.memoria) < tamano_batch:
            raise ValueError("No hay suficientes muestras en el buffer.")

        num_guiadas = int(tamano_batch * self.fraccion_guiada)
        num_aleatorias = tamano_batch - num_guiadas

        lista_memoria = list(self.memoria)

        lote_aleatorio = (
            random.sample(lista_memoria, num_aleatorias)
            if num_aleatorias > 0
            else []
        )

        lote_guiado = []

        if num_guiadas > 0:
            pesos = np.array(
                [
                    self.feromonas[transicion["pheromone_key"]] ** self.influencia_feromona
                    for transicion in lista_memoria
                ],
                dtype=np.float64
            )

            pesos = pesos + 1e-8
            probabilidades = pesos / pesos.sum()

            indices_elegidos = np.random.choice(
                len(lista_memoria),
                size=num_guiadas,
                replace=False,
                p=probabilidades
            )

            lote_guiado = [
                lista_memoria[indice]
                for indice in indices_elegidos
            ]

        lote = lote_aleatorio + lote_guiado
        random.shuffle(lote)

        self.muestras_aleatorias += len(lote_aleatorio)
        self.muestras_guiadas += len(lote_guiado)

        estados = torch.tensor(
            np.array([transicion["state"] for transicion in lote]),
            dtype=torch.float32
        )

        acciones = torch.tensor(
            [transicion["action"] for transicion in lote],
            dtype=torch.long
        ).unsqueeze(1)

        recompensas = torch.tensor(
            [transicion["reward"] for transicion in lote],
            dtype=torch.float32
        ).unsqueeze(1)

        siguientes_estados = torch.tensor(
            np.array([transicion["next_state"] for transicion in lote]),
            dtype=torch.float32
        )

        terminados = torch.tensor(
            [transicion["done"] for transicion in lote],
            dtype=torch.float32
        ).unsqueeze(1)

        claves_feromona = [
            transicion["pheromone_key"]
            for transicion in lote
        ]

        return estados, acciones, recompensas, siguientes_estados, terminados, claves_feromona

    def diagnosticos(self):
        valores_feromona = np.array(
            list(self.feromonas.values()),
            dtype=np.float32
        )

        if len(valores_feromona) == 0:
            return {
                "pheromone_mean": 0.0,
                "pheromone_max": 0.0,
                "pheromone_min": 0.0,
                "pheromone_concentration": 0.0,
                "guided_samples": self.muestras_guiadas,
                "random_samples": self.muestras_aleatorias,
                "deposit_count": self.num_depositos,
                "evaporation_count": self.num_evaporaciones,
                "num_pheromone_entries": 0
            }

        suma_total = valores_feromona.sum() + 1e-8
        probabilidades = valores_feromona / suma_total

        concentracion = float(np.sum(probabilidades ** 2))

        return {
            "pheromone_mean": float(valores_feromona.mean()),
            "pheromone_max": float(valores_feromona.max()),
            "pheromone_min": float(valores_feromona.min()),
            "pheromone_concentration": concentracion,
            "guided_samples": self.muestras_guiadas,
            "random_samples": self.muestras_aleatorias,
            "deposit_count": self.num_depositos,
            "evaporation_count": self.num_evaporaciones,
            "num_pheromone_entries": int(len(valores_feromona))
        }

    def __len__(self):
        return len(self.memoria)




class QNetwork(nn.Module):
    def __init__(self, dimension_estado, num_acciones, tamano_oculto=128):
        super().__init__()

        self.red = nn.Sequential(
            nn.Linear(dimension_estado, tamano_oculto),
            nn.ReLU(),
            nn.Linear(tamano_oculto, tamano_oculto),
            nn.ReLU(),
            nn.Linear(tamano_oculto, num_acciones)
        )

    def forward(self, entrada):
        return self.red(entrada)




class DQNACOAgent:
    def __init__(
        self,
        dimension_estado,
        num_acciones,
        limite_estado_bajo,
        limite_estado_alto,
        tamano_oculto=128,
        tasa_aprendizaje=1e-3,
        gamma=0.99,
        tamano_batch=64,
        capacidad_replay=50000,
        frecuencia_actualizacion_target=500,
        epsilon_inicial=1.0,
        epsilon_final=0.05,
        decaimiento_epsilon=0.995,
        num_bins=6,
        feromona_inicial=1.0,
        tasa_evaporacion=0.2,
        fraccion_guiada=0.5,
        influencia_feromona=1.0,
        frecuencia_evaporacion=50,
        dispositivo="cpu"
    ):
        self.dimension_estado = dimension_estado
        self.num_acciones = num_acciones

        self.gamma = gamma
        self.tamano_batch = tamano_batch
        self.frecuencia_actualizacion_target = frecuencia_actualizacion_target
        self.frecuencia_evaporacion = frecuencia_evaporacion

        self.epsilon = epsilon_inicial
        self.epsilon_final = epsilon_final
        self.decaimiento_epsilon = decaimiento_epsilon

        self.dispositivo = torch.device(dispositivo)

        self.red_principal = QNetwork(
            dimension_estado,
            num_acciones,
            tamano_oculto
        ).to(self.dispositivo)

        self.red_objetivo = QNetwork(
            dimension_estado,
            num_acciones,
            tamano_oculto
        ).to(self.dispositivo)

        self.red_objetivo.load_state_dict(self.red_principal.state_dict())
        self.red_objetivo.eval()

        self.optimizador = optim.Adam(
            self.red_principal.parameters(),
            lr=tasa_aprendizaje
        )

        self.replay_buffer = ACOReplayBuffer(
            capacidad=capacidad_replay,
            limite_estado_bajo=limite_estado_bajo,
            limite_estado_alto=limite_estado_alto,
            num_acciones=num_acciones,
            num_bins=num_bins,
            feromona_inicial=feromona_inicial,
            tasa_evaporacion=tasa_evaporacion,
            fraccion_guiada=fraccion_guiada,
            influencia_feromona=influencia_feromona
        )

        self.pasos_entrenamiento = 0
        self.tiempo_aco_total = 0.0

    def seleccionar_accion(self, estado):
        if random.random() < self.epsilon:
            return random.randrange(self.num_acciones)

        estado_tensor = torch.tensor(
            estado,
            dtype=torch.float32
        ).unsqueeze(0).to(self.dispositivo)

        with torch.no_grad():
            valores_q = self.red_principal(estado_tensor)

        return int(torch.argmax(valores_q, dim=1).item())

    def entrenar_paso(self):
        if len(self.replay_buffer) < self.tamano_batch:
            return None, None, None

       
        inicio_aco = time.time()

        estados, acciones, recompensas, siguientes_estados, terminados, claves_feromona = (
            self.replay_buffer.muestrear(self.tamano_batch)
        )

        tiempo_muestreo_aco = time.time() - inicio_aco
        self.tiempo_aco_total += tiempo_muestreo_aco

        estados = estados.to(self.dispositivo)
        acciones = acciones.to(self.dispositivo)
        recompensas = recompensas.to(self.dispositivo)
        siguientes_estados = siguientes_estados.to(self.dispositivo)
        terminados = terminados.to(self.dispositivo)

        valores_q = self.red_principal(estados).gather(1, acciones)

        with torch.no_grad():
            siguientes_valores_q = self.red_objetivo(
                siguientes_estados
            ).max(dim=1, keepdim=True)[0]

            objetivos_q = recompensas + self.gamma * siguientes_valores_q * (1.0 - terminados)

        errores_td = objetivos_q - valores_q

        perdida = nn.SmoothL1Loss()(valores_q, objetivos_q)

        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red_principal.parameters(), max_norm=10.0)
        self.optimizador.step()

        self.pasos_entrenamiento += 1

       
        inicio_aco = time.time()

        errores_td_np = errores_td.detach().abs().cpu().numpy().flatten()
        self.replay_buffer.depositar(claves_feromona, errores_td_np)

        if self.pasos_entrenamiento % self.frecuencia_evaporacion == 0:
            self.replay_buffer.evaporar()

        self.tiempo_aco_total += time.time() - inicio_aco

     
        if self.pasos_entrenamiento % self.frecuencia_actualizacion_target == 0:
            self.red_objetivo.load_state_dict(self.red_principal.state_dict())

        q_medio = valores_q.detach().mean().item()
        error_td_medio = float(np.mean(errores_td_np))

        return perdida.item(), q_medio, error_td_medio

    def actualizar_epsilon(self):
        self.epsilon = max(
            self.epsilon_final,
            self.epsilon * self.decaimiento_epsilon
        )




def set_seed(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)




def train_aco(
    seed=0,
    episodes=200,
    hidden_size=128,
    lr=1e-3,
    gamma=0.99,
    batch_size=64,
    rho=0.2,
    guided_fraction=0.5,
    alpha=1.0,
    n_bins=6,
    output_dir="logs/aco"
):
    set_seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    entorno = gym.make("Acrobot-v1")
    _, _ = entorno.reset(seed=seed)
    entorno.action_space.seed(seed)

    dimension_estado = entorno.observation_space.shape[0]
    num_acciones = entorno.action_space.n

    agente = DQNACOAgent(
        dimension_estado=dimension_estado,
        num_acciones=num_acciones,
        limite_estado_bajo=entorno.observation_space.low,
        limite_estado_alto=entorno.observation_space.high,
        tamano_oculto=hidden_size,
        tasa_aprendizaje=lr,
        gamma=gamma,
        tamano_batch=batch_size,
        tasa_evaporacion=rho,
        fraccion_guiada=guided_fraction,
        influencia_feromona=alpha,
        num_bins=n_bins,
        dispositivo="cpu"
    )

    ruta_csv = os.path.join(output_dir, f"aco_seed_{seed}.csv")

    pasos_totales = 0
    tiempo_inicio = time.time()

    registros = []
    historial_retornos = []

    print("Entrenando DQN + ACO Pheromone Replay en Acrobot-v1")
    print(f"Seed: {seed}")
    print(f"Episodes: {episodes}")
    print(f"State dim: {dimension_estado}")
    print(f"Action dim: {num_acciones}")
    print(f"rho: {rho}")
    print(f"guided_fraction: {guided_fraction}")
    print(f"alpha: {alpha}")
    print("-" * 60)

    for episodio in range(1, episodes + 1):
        estado, _ = entorno.reset(seed=seed + episodio)

        retorno_episodio = 0.0
        perdidas_episodio = []
        valores_q_episodio = []
        errores_td_episodio = []
        pasos_episodio = 0

        terminado = False
        truncado = False

        while not (terminado or truncado):
            accion = agente.seleccionar_accion(estado)

            siguiente_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
            fin_episodio = terminado or truncado

            agente.replay_buffer.guardar(
                estado,
                accion,
                recompensa,
                siguiente_estado,
                fin_episodio
            )

            perdida, q_medio, error_td_medio = agente.entrenar_paso()

            if perdida is not None:
                perdidas_episodio.append(perdida)

            if q_medio is not None:
                valores_q_episodio.append(q_medio)

            if error_td_medio is not None:
                errores_td_episodio.append(error_td_medio)

            estado = siguiente_estado
            retorno_episodio += recompensa
            pasos_episodio += 1
            pasos_totales += 1

        agente.actualizar_epsilon()

        perdida_media = float(np.mean(perdidas_episodio)) if perdidas_episodio else 0.0
        q_medio_episodio = float(np.mean(valores_q_episodio)) if valores_q_episodio else 0.0
        error_td_medio_episodio = float(np.mean(errores_td_episodio)) if errores_td_episodio else 0.0

        tiempo_transcurrido = time.time() - tiempo_inicio
        diagnosticos = agente.replay_buffer.diagnosticos()

        historial_retornos.append(retorno_episodio)

        registro = {
            "episode": episodio,
            "episode_steps": pasos_episodio,
            "total_steps": pasos_totales,
            "return": retorno_episodio,
            "epsilon": agente.epsilon,
            "loss": perdida_media,
            "mean_q": q_medio_episodio,
            "mean_td_error": error_td_medio_episodio,
            "time": tiempo_transcurrido,
            "aco_time_total": agente.tiempo_aco_total,
            "pheromone_mean": diagnosticos["pheromone_mean"],
            "pheromone_max": diagnosticos["pheromone_max"],
            "pheromone_min": diagnosticos["pheromone_min"],
            "pheromone_concentration": diagnosticos["pheromone_concentration"],
            "guided_samples": diagnosticos["guided_samples"],
            "random_samples": diagnosticos["random_samples"],
            "deposit_count": diagnosticos["deposit_count"],
            "evaporation_count": diagnosticos["evaporation_count"],
            "num_pheromone_entries": diagnosticos["num_pheromone_entries"]
        }

        registros.append(registro)

        if episodio % 10 == 0 or episodio == episodes:
            retorno_medio_10 = np.mean(historial_retornos[-10:])

            print(
                f"Episode {episodio:4d} | "
                f"Return: {retorno_episodio:8.2f} | "
                f"Avg10: {retorno_medio_10:8.2f} | "
                f"Epsilon: {agente.epsilon:.3f} | "
                f"Loss: {perdida_media:.4f} | "
                f"PheroMean: {diagnosticos['pheromone_mean']:.4f} | "
                f"PheroMax: {diagnosticos['pheromone_max']:.4f}"
            )

    entorno.close()

    with open(ruta_csv, mode="w", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=registros[0].keys())
        escritor.writeheader()
        escritor.writerows(registros)

    print("-" * 60)
    print("Entrenamiento híbrido terminado.")
    print(f"CSV guardado en: {ruta_csv}")

    return ruta_csv


if __name__ == "__main__":
    train_aco(
        seed=0,
        episodes=200,
        hidden_size=128,
        lr=1e-3,
        gamma=0.99,
        batch_size=64,
        rho=0.2,
        guided_fraction=0.5,
        alpha=1.0,
        n_bins=6
    )