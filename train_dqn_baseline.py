import os
import csv
import time
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim




class ReplayBuffer:
    def __init__(self, capacidad):
        self.memoria = deque(maxlen=capacidad)

    def push(self, estado, accion, recompensa, siguiente_estado, terminado):
        self.memoria.append((estado, accion, recompensa, siguiente_estado, terminado))

    def sample(self, tamano_batch):
        lote = random.sample(self.memoria, tamano_batch)

        estados, acciones, recompensas, siguientes_estados, terminados = zip(*lote)

        estados = torch.tensor(np.array(estados), dtype=torch.float32)
        acciones = torch.tensor(acciones, dtype=torch.long).unsqueeze(1)
        recompensas = torch.tensor(recompensas, dtype=torch.float32).unsqueeze(1)
        siguientes_estados = torch.tensor(np.array(siguientes_estados), dtype=torch.float32)
        terminados = torch.tensor(terminados, dtype=torch.float32).unsqueeze(1)

        return estados, acciones, recompensas, siguientes_estados, terminados

    def __len__(self):
        return len(self.memoria)




class QNetwork(nn.Module):
    def __init__(self, dimension_estado, numero_acciones, tamano_oculto=128):
        super().__init__()

        self.red = nn.Sequential(
            nn.Linear(dimension_estado, tamano_oculto),
            nn.ReLU(),
            nn.Linear(tamano_oculto, tamano_oculto),
            nn.ReLU(),
            nn.Linear(tamano_oculto, numero_acciones)
        )

    def forward(self, entrada):
        return self.red(entrada)




class DQNAgent:
    def __init__(
        self,
        dimension_estado,
        numero_acciones,
        tamano_oculto=128,
        tasa_aprendizaje=1e-3,
        gamma=0.99,
        tamano_batch=64,
        capacidad_replay=50000,
        frecuencia_actualizacion_target=500,
        epsilon_inicial=1.0,
        epsilon_final=0.05,
        decaimiento_epsilon=0.995,
        dispositivo="cpu"
    ):
        self.dimension_estado = dimension_estado
        self.numero_acciones = numero_acciones

        self.gamma = gamma
        self.tamano_batch = tamano_batch
        self.frecuencia_actualizacion_target = frecuencia_actualizacion_target

        self.epsilon = epsilon_inicial
        self.epsilon_final = epsilon_final
        self.decaimiento_epsilon = decaimiento_epsilon

        self.dispositivo = torch.device(dispositivo)

        self.red_principal = QNetwork(
            dimension_estado,
            numero_acciones,
            tamano_oculto
        ).to(self.dispositivo)

        self.red_objetivo = QNetwork(
            dimension_estado,
            numero_acciones,
            tamano_oculto
        ).to(self.dispositivo)

        self.red_objetivo.load_state_dict(self.red_principal.state_dict())
        self.red_objetivo.eval()

        self.optimizador = optim.Adam(
            self.red_principal.parameters(),
            lr=tasa_aprendizaje
        )

        self.replay_buffer = ReplayBuffer(capacidad_replay)

        self.pasos_entrenamiento = 0

    def select_action(self, estado):
        if random.random() < self.epsilon:
            return random.randrange(self.numero_acciones)

        estado_tensor = torch.tensor(
            estado,
            dtype=torch.float32
        ).unsqueeze(0).to(self.dispositivo)

        with torch.no_grad():
            valores_q = self.red_principal(estado_tensor)

        return int(torch.argmax(valores_q, dim=1).item())

    def train_step(self):
        if len(self.replay_buffer) < self.tamano_batch:
            return None, None

        estados, acciones, recompensas, siguientes_estados, terminados = (
            self.replay_buffer.sample(self.tamano_batch)
        )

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

            objetivos_q = recompensas + self.gamma * siguientes_valores_q * (1 - terminados)

        perdida = nn.SmoothL1Loss()(valores_q, objetivos_q)

        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red_principal.parameters(), max_norm=10.0)
        self.optimizador.step()

        self.pasos_entrenamiento += 1

        if self.pasos_entrenamiento % self.frecuencia_actualizacion_target == 0:
            self.red_objetivo.load_state_dict(self.red_principal.state_dict())

        q_medio = valores_q.detach().mean().item()

        return perdida.item(), q_medio

    def update_epsilon(self):
        self.epsilon = max(
            self.epsilon_final,
            self.epsilon * self.decaimiento_epsilon
        )




def set_seed(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)




def train_baseline(
    seed=0,
    episodes=200,
    hidden_size=128,
    lr=1e-3,
    gamma=0.99,
    batch_size=64,
    output_dir="logs/baseline"
):
    set_seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    entorno = gym.make("Acrobot-v1")
    _, _ = entorno.reset(seed=seed)
    entorno.action_space.seed(seed)

    dimension_estado = entorno.observation_space.shape[0]
    numero_acciones = entorno.action_space.n

    agente = DQNAgent(
        dimension_estado=dimension_estado,
        numero_acciones=numero_acciones,
        tamano_oculto=hidden_size,
        tasa_aprendizaje=lr,
        gamma=gamma,
        tamano_batch=batch_size,
        dispositivo="cpu"
    )

    ruta_csv = os.path.join(output_dir, f"baseline_seed_{seed}.csv")

    pasos_totales = 0
    tiempo_inicio = time.time()

    registros = []
    historial_retornos = []

    print("Entrenando DQN baseline en Acrobot-v1")
    print(f"Seed: {seed}")
    print(f"Episodes: {episodes}")
    print(f"State dim: {dimension_estado}")
    print(f"Action dim: {numero_acciones}")
    print("-" * 50)

    for episodio in range(1, episodes + 1):
        estado, _ = entorno.reset(seed=seed + episodio)

        retorno_episodio = 0.0
        perdidas_episodio = []
        valores_q_episodio = []
        pasos_episodio = 0

        terminado = False
        truncado = False

        while not (terminado or truncado):
            accion = agente.select_action(estado)

            siguiente_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
            fin_episodio = terminado or truncado

            agente.replay_buffer.push(
                estado,
                accion,
                recompensa,
                siguiente_estado,
                fin_episodio
            )

            perdida, q_medio = agente.train_step()

            if perdida is not None:
                perdidas_episodio.append(perdida)

            if q_medio is not None:
                valores_q_episodio.append(q_medio)

            estado = siguiente_estado
            retorno_episodio += recompensa
            pasos_episodio += 1
            pasos_totales += 1

        agente.update_epsilon()

        perdida_media = float(np.mean(perdidas_episodio)) if perdidas_episodio else 0.0
        q_medio_episodio = float(np.mean(valores_q_episodio)) if valores_q_episodio else 0.0
        tiempo_transcurrido = time.time() - tiempo_inicio

        historial_retornos.append(retorno_episodio)

        registro = {
            "episode": episodio,
            "episode_steps": pasos_episodio,
            "total_steps": pasos_totales,
            "return": retorno_episodio,
            "epsilon": agente.epsilon,
            "loss": perdida_media,
            "mean_q": q_medio_episodio,
            "time": tiempo_transcurrido
        }

        registros.append(registro)

        if episodio % 10 == 0 or episodio == episodes:
            retorno_medio_10 = np.mean(historial_retornos[-10:])

            print(
                f"Episode {episodio:4d} | "
                f"Return: {retorno_episodio:8.2f} | "
                f"Avg10: {retorno_medio_10:8.2f} | "
                f"Epsilon: {agente.epsilon:.3f} | "
                f"Loss: {perdida_media:.4f}"
            )

    entorno.close()

    with open(ruta_csv, mode="w", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=registros[0].keys())
        escritor.writeheader()
        escritor.writerows(registros)

    print("-" * 50)
    print("Entrenamiento terminado.")
    print(f"CSV guardado en: {ruta_csv}")

    return ruta_csv


if __name__ == "__main__":
    train_baseline(
        seed=0,
        episodes=200,
        hidden_size=128,
        lr=1e-3,
        gamma=0.99,
        batch_size=64
    )