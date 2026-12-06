# Guía de Ejecución y Funcionamiento de Gráficos

Este documento detalla los requisitos técnicos necesarios para ejecutar el proyecto y explica el comportamiento de las ventanas interactivas durante la visualización de resultados.

## 📋 Requerimientos e Instalación

Para correr este código correctamente en tu computadora, necesitas tener instalado lo siguiente:

### 1. Software Base
* **Python 3.8 o superior:** Lenguaje base para ejecutar el script. (En Windows, asegúrate de marcar la casilla *"Add Python to PATH"* durante la instalación).
* **Entorno gráfico (GUI):** Si ejecutas el código desde una terminal en Linux o WSL, necesitas tener instalado el soporte gráfico (`python3-tk`) para que las ventanas de las gráficas puedan abrirse.

### 2. Librerías de Python
Abre tu terminal o símbolo del sistema (CMD) y ejecuta el siguiente comando para instalar todas las dependencias necesarias:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
