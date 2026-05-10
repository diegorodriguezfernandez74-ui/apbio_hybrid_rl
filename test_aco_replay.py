import random
from collections import deque, defaultdict

import gymnasium as gym
import numpy as np
import torch


class ACOReplayBuffer:
   

    def __init__(
        self,
        capacidad=50000,
        limite_estado_bajo=None,
        limite_estado_alto=None,
        num_bins=6,
        num_acciones=3,
        feromona_inicial=1.0,
        tasa_evaporacion=0.2,
        fraccion_guiada=0.5,
        influencia_feromona=1.0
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

        self.feromonas = defaultdict(lambda: self.feromona_inicial)

        self.muestras_guiadas = 0
        self.muestras_aleatorias = 0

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

        # Asegura que exista la feromona para ese par bucket-acción.
        _ = self.feromonas[clave_feromona]

    def evaporar(self):
       
        for clave in list(self.feromonas.keys()):
            self.feromonas[clave] *= (1.0 - self.tasa_evaporacion)
            self.feromonas[clave] = max(self.feromonas[clave], 1e-6)

    def depositar(self, claves_feromona, cantidades):
        
        for clave, cantidad in zip(claves_feromona, cantidades):
            cantidad = float(abs(cantidad))
            self.feromonas[clave] += cantidad

    def muestrear(self, tamano_batch):
        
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

            lote_guiado = [lista_memoria[indice] for indice in indices_elegidos]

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
                "pheromone_concentration": 0.0,
                "guided_samples": self.muestras_guiadas,
                "random_samples": self.muestras_aleatorias
            }

        suma_total = valores_feromona.sum() + 1e-8
        probabilidades = valores_feromona / suma_total

        
        concentracion = float(np.sum(probabilidades ** 2))

        return {
            "pheromone_mean": float(valores_feromona.mean()),
            "pheromone_max": float(valores_feromona.max()),
            "pheromone_concentration": concentracion,
            "guided_samples": self.muestras_guiadas,
            "random_samples": self.muestras_aleatorias
        }

    def __len__(self):
        return len(self.memoria)


if __name__ == "__main__":
    entorno = gym.make("Acrobot-v1")

    _, _ = entorno.reset(seed=0)

    buffer = ACOReplayBuffer(
        capacidad=1000,
        limite_estado_bajo=entorno.observation_space.low,
        limite_estado_alto=entorno.observation_space.high,
        num_bins=6,
        num_acciones=entorno.action_space.n,
        feromona_inicial=1.0,
        tasa_evaporacion=0.2,
        fraccion_guiada=0.5,
        influencia_feromona=1.0
    )

    estado, _ = entorno.reset(seed=0)

    for paso in range(300):
        accion = entorno.action_space.sample()

        siguiente_estado, recompensa, terminado, truncado, _ = entorno.step(accion)
        fin_episodio = terminado or truncado

        buffer.guardar(
            estado,
            accion,
            recompensa,
            siguiente_estado,
            fin_episodio
        )

        estado = siguiente_estado

        if fin_episodio:
            estado, _ = entorno.reset()

    print("Tamaño del buffer:", len(buffer))
    print("Diagnóstico inicial:", buffer.diagnosticos())

    estados, acciones, recompensas, siguientes_estados, terminados, claves = (
        buffer.muestrear(tamano_batch=32)
    )

    print("Batch estados:", estados.shape)
    print("Batch acciones:", acciones.shape)
    print("Número de claves de feromona:", len(claves))

    errores_td_falsos = np.random.rand(len(claves))
    buffer.depositar(claves, errores_td_falsos)

    print("Diagnóstico tras depósito:", buffer.diagnosticos())

    # Simulamos evaporación.
    buffer.evaporar()

    print("Diagnóstico tras evaporación:", buffer.diagnosticos())

    entorno.close()