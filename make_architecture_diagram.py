import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# Configuración

FIGURES_DIR = "figures"
OUTPUT_PNG = os.path.join(FIGURES_DIR, "architecture_diagram.png")
OUTPUT_PDF = os.path.join(FIGURES_DIR, "architecture_diagram.pdf")




def add_box(ax, x, y, w, h, text, fontsize=10):
    """
    Dibuja una caja con esquinas redondeadas y texto centrado.
    """
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.03",
        linewidth=1.5,
        edgecolor="black",
        facecolor="white",
    )
    ax.add_patch(box)

    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        wrap=True,
    )


def add_arrow(ax, x1, y1, x2, y2, text=None, fontsize=8):
    """
    Dibuja una flecha entre dos puntos y, opcionalmente, añade una etiqueta.
    """
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            linewidth=1.4,
            color="black",
            shrinkA=2,
            shrinkB=2,
        ),
    )

    if text:
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
        )




def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")



    ax.text(
        7,
        7.55,
        "Arquitectura del sistema híbrido DQN + ACO Pheromone Replay",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
    )



    add_box(
        ax,
        0.6,
        5.75,
        2.4,
        0.9,
        "Entorno\nAcrobot-v1",
        fontsize=11,
    )

    add_box(
        ax,
        4.0,
        5.75,
        2.4,
        0.9,
        "Agente DQN\npolítica ε-greedy",
        fontsize=11,
    )

    add_box(
        ax,
        7.4,
        5.75,
        2.5,
        0.9,
        "Red Q principal\npolicy network",
        fontsize=10,
    )

    add_box(
        ax,
        10.8,
        5.75,
        2.5,
        0.9,
        "Target network\nobjetivo Q",
        fontsize=10,
    )

    add_arrow(
        ax,
        3.0,
        6.25,
        4.0,
        6.25,
        "estado s,\nrecompensa r",
    )

    add_arrow(
        ax,
        4.0,
        5.95,
        3.0,
        5.95,
        "acción a",
    )

    add_arrow(
        ax,
        6.4,
        6.2,
        7.4,
        6.2,
        "estado s",
    )

    add_arrow(
        ax,
        9.9,
        6.2,
        10.8,
        6.2,
        "copia periódica\npesos",
    )



    add_box(
        ax,
        0.6,
        3.75,
        2.9,
        0.9,
        "Transición\n(s, a, r, s', done)",
        fontsize=10,
    )

    add_box(
        ax,
        4.1,
        3.75,
        2.8,
        0.9,
        "ACO Replay Buffer\nmemoria de experiencias",
        fontsize=10,
    )

    add_box(
        ax,
        4.1,
        2.25,
        2.8,
        0.9,
        "Discretización\nbucket_estado + acción",
        fontsize=10,
    )

    add_box(
        ax,
        8.0,
        2.25,
        2.8,
        0.9,
        "Tabla de feromonas\nτ(bucket, acción)",
        fontsize=10,
    )

    add_box(
        ax,
        8.0,
        3.75,
        2.8,
        0.9,
        "Batch híbrido\naleatorio + guiado",
        fontsize=10,
    )

    add_box(
        ax,
        8.0,
        0.75,
        2.8,
        0.9,
        "Actualización ACO\ndepósito + evaporación",
        fontsize=10,
    )

    # Entorno genera transiciones
    add_arrow(
        ax,
        1.8,
        5.75,
        1.8,
        4.65,
        "interacción",
    )

    # Transición se guarda
    add_arrow(
        ax,
        3.5,
        4.2,
        4.1,
        4.2,
        "guardar",
    )

    # Replay buffer discretiza claves
    add_arrow(
        ax,
        5.5,
        3.75,
        5.5,
        3.15,
        "estado continuo",
    )

    # Discretización actualiza tabla de feromonas
    add_arrow(
        ax,
        6.9,
        2.7,
        8.0,
        2.7,
        "clave",
    )

    # Feromonas guían batch
    add_arrow(
        ax,
        9.4,
        3.15,
        9.4,
        3.75,
        "probabilidad\npor feromona",
    )

    # Batch entrena DQN
    add_arrow(
        ax,
        8.0,
        4.25,
        6.4,
        5.75,
        "mini-batch\nentrenamiento",
    )

    # DQN calcula pérdida usando target network
    add_arrow(
        ax,
        10.8,
        5.75,
        10.8,
        4.65,
        "cálculo\nobjetivo Q",
    )

    add_arrow(
        ax,
        9.4,
        3.75,
        9.4,
        1.65,
        "error TD",
    )

    # Actualización ACO modifica feromonas
    add_arrow(
        ax,
        8.0,
        1.2,
        6.9,
        2.35,
        "actualiza τ",
    )



    ax.text(
        7,
        0.25,
        "El módulo ACO actúa en la memoria de experiencia: guía parte del batch y se actualiza con el error TD del DQN.",
        ha="center",
        va="center",
        fontsize=10,
    )

    plt.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight")
    plt.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.close()

    print(f"Diagrama guardado en: {OUTPUT_PNG}")
    print(f"Diagrama guardado en: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
