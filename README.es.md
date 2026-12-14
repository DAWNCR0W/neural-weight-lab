![Neural Weight Lab. Edita un peso y observa cómo cambia la respuesta.](docs/images/banner.svg)

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · **Español**

[![Verificación](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
[Inicio rápido](#inicio-rápido) · [Modelos](#cargar-un-modelo) · [Cuantización](#convertir-pesos-cuantizados) · [IA y MCP](#trabajar-con-un-asistente-de-ia) · [Investigación](#cómo-funciona) · [Referencia completa](docs/workbench-reference.md)

# Neural Weight Lab

El selector de idioma está en la barra superior. La interfaz usa el idioma del navegador de forma predeterminada y recuerda el que elijas. La interfaz y el asistente admiten inglés, coreano, japonés, chino simplificado y español. Los prompts y los datos de los tokens conservan su forma original.

**¿Qué peso cambia la siguiente palabra?** Elige una frase, pulsa un token predicho y prueba un valor nuevo. El estudio de pesos vuelve a ejecutar el modelo, muestra la nueva respuesta y comprueba qué ha cambiado en otras entradas. Puedes aplicar el cambio medido, deshacerlo o exportar un punto de control aparte. Los pesos de origen se conservan intactos.

![Grabación en Chrome en la que se busca un peso, se introduce 0.50, se comparan las respuestas y se aplica y deshace la edición](docs/images/weight-studio.gif)

*Grabado en el entorno de trabajo local. En esta demostración, el modelo pequeño de caracteres cambia deliberadamente una respuesta conocida de 4 a 6. Se modifica un solo peso y se usa un ejemplo del conjunto de entrenamiento.*

## Inicio rápido

Usa Python 3.11 o 3.12 en un entorno nuevo. Ejecuta estos comandos desde la copia local del repositorio para acceder a las funciones de desarrollo que se muestran aquí.

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

En Windows PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`. La interfaz viene incluida en el paquete de Python y funciona sin compilar el frontend por separado ni introducir una clave de servicio.

1. Abre [127.0.0.1:8765](http://127.0.0.1:8765/) y pulsa **Probar la demo**. La primera vez se entrena un modelo pequeño en tu equipo y se abre el primer ensayo con mediciones.
2. Mueve el control deslizante o escribe `0.50` en **Valor de prueba**. Observa qué token queda primero y con qué probabilidad. **Comparar texto** genera las continuaciones de ambas versiones.
3. Revisa **¿A qué otras entradas afecta?** antes de aplicar la edición. **Aplicar un peso** cambia el valor en la sesión actual. **Deshacer este cambio** recupera el valor anterior. Usa **Exportar** para conservar tus cambios.

Abre **Búsqueda rápida** con `⌘K` o `Ctrl+K`. Busca una herramienta o un tensor por su nombre. En la demo, pega `head.weight[13, 1]` y pulsa Intro para seleccionar esa celda. Elige **Probar en el estudio** para cambiar su valor.

Para buscar en todo el modelo, el **Atlas de pesos** de **Experimentos** puede indexar cada coordenada almacenada, distinguir las estimaciones de las intervenciones finitas y reanudar un análisis parcial. [Guía del estudio de pesos](docs/why-edit-this-weight.md) · [Atlas y línea de comandos](docs/workbench-reference.md#map-every-weight)

## Un ejemplo real

En Qwen2.5-1.5B, poner a cero `model.layers.27.mlp.down_proj.weight[752, 6305]` redujo la probabilidad del token seleccionado en un saludo en coreano del **73.94 % al 55.35 %**. El token siguió en primer lugar. Los textos generados se diferenciaron a partir del tercer token. [Reproducir el experimento](docs/why-edit-this-weight.md#run-the-qwen-example-locally)

![Ejecución real de Qwen2.5-1.5B con un peso interno, su efecto medido y las entradas de comparación](docs/images/weight-studio-es.png)

Un segundo experimento usó [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) convertido a FP16. Cambiamos `lm_head.weight[20, 85]` de `-0.0244598388671875` a `0.1771240234375`. El token objetivo era el dígito `5`.

| Entrada | Primer token antes del cambio | Primer token en la nueva ejecución | Cambio en la probabilidad de 5 |
| --- | --- | --- | --- |
| What is 2+2? | 4 | 5 | +51.32 puntos porcentuales |
| What is 3+3? | 6 | 6 | +0.16 puntos porcentuales |

Al aplicar la edición, el modelo respondió `5` a la primera entrada. Al deshacerla, volvió a responder `4`. La respuesta de control se mantuvo, aunque su distribución de probabilidades cambió. Estas observaciones corresponden a los dos prompts con su formato exacto. [Entradas completas, hashes del modelo, probabilidades, aplicación y deshacer](docs/evidence/qwen-gguf-studio.json)

## Cargar un modelo

Usa **Buscar y descargar** en la **Biblioteca de modelos** para buscar en Hugging Face. Revisa el commit fijado, los archivos seleccionados, los requisitos de acceso y el espacio necesario. Puedes seguir o cancelar una descarga. En **En este equipo** puedes abrir modelos locales, enviar las descargas gestionadas a la papelera y restaurarlas. Usa un token de lectura solo cuando el repositorio lo exija. [Configuración y privacidad de Hugging Face Hub](docs/hub.md)

<details>
<summary>Ver la biblioteca de modelos en Chrome</summary>

![Búsqueda real en Hugging Face desde el entorno de trabajo](docs/images/model-library-es.png)

</details>

Puedes inspeccionar archivos SafeTensors, tanto individuales como divididos en fragmentos. Para ejecutar el modelo también necesitas un modelo de texto autónomo compatible, su tokenizador y memoria suficiente. **Comprobar requisitos** muestra los metadatos. **Verificar ejecución** realiza una pasada real por el modelo. El motor usa código del modelo instalado localmente y mantiene deshabilitado el código remoto del punto de control.

El límite predeterminado de ejecución es de **100 millones de valores almacenados**. Los archivos de mayor tamaño se pueden explorar. Si tu equipo tiene memoria suficiente, reinicia el servidor con un límite explícito. Este comando permite ejecutar el ejemplo anterior con Qwen 1.5B.

```sh
nwl serve --models-dir models --device cpu --execution-dtype reference --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

El presupuesto de memoria comprueba los búferes conocidos. Reserva memoria adicional para las activaciones, las copias temporales y el sistema operativo. CUDA y MPS requieren instalaciones locales compatibles de PyTorch. [Guía de dispositivos y precisión](docs/model-compatibility.md)

Las pruebas en CPU incluyen modelos pequeños de **70 arquitecturas de Transformers**, entre ellas GPT-2, Llama, Qwen, Gemma, Mistral, DeepSeek, BLOOM, OLMo y Mamba. Las pruebas comprueban las puntuaciones, la generación y la edición y restauración de un solo peso. La búsqueda de candidatos internos y las fórmulas de la capa de salida dependen de la estructura del modelo. Un modelo preentrenado de tamaño completo puede tener requisitos adicionales. [Matriz de familias de modelos](docs/model-families.md) · [Navegación de expertos en modelos MoE](docs/expert-workbench.md)

## Convertir pesos cuantizados

Abre **Convertir modelos**. Comprueba el formato y el espacio necesario, elige FP16 o FP32 y abre la nueva carpeta de SafeTensors. La conversión reconstruye los valores a partir de los códigos y los factores de escala almacenados. Los valores originales que se perdieron durante la cuantización son irrecuperables. Las ediciones y mediciones posteriores usan la copia convertida.

| Entrada | Formatos compatibles |
| --- | --- |
| [GGUF](docs/gguf.md) | Un único archivo v2 o v3 en orden little-endian. Admite codificaciones como Q4_K, Q5_K, Q8_0 e IQ4_NL. Los modelos con estructura compatible de Llama, Qwen2 y Qwen3 también se pueden ejecutar. Otros formatos que se pueden decodificar están disponibles para inspección. |
| [AWQ, GPTQ y MLX](docs/packed-import.md) | AutoAWQ GEMM de 4 bits, GPTQ v1 y v2 de 2, 3, 4 u 8 bits y grupos afines de MLX. |
| [Formatos con escala](docs/scaled-import.md) | Variantes compatibles de FP8 E4M3 y E5M2, FBGEMM FP8, pesos de 8 bits en compressed-tensors y formatos INT8, NF4 y FP4 de bitsandbytes. |

La disposición exacta de los datos empaquetados y los metadatos de escala determinan la compatibilidad. La vista previa indica qué variantes no se admiten. La copia densa puede ocupar mucho más espacio que la descarga. [API de conversión y límites](docs/conversions.md)

## Trabajar con un asistente de IA

En el **estudio de pesos**, usa **Planificar con IA** para convertir un objetivo en prompts editables. Después de comprobar un cambio en el modelo, **Explicar con IA** te ayuda a interpretar cómo varió una probabilidad. Elige OpenAI, Anthropic, Gemini o un servicio local compatible con la API de OpenAI. Puedes revisar el JSON y el destino antes de enviarlo. De forma predeterminada, la solicitud de explicación incluye el método, el nombre del tensor, las coordenadas, los valores y las mediciones. Puedes optar por incluir los prompts y el texto generado. Los servicios en la nube pueden generar cargos. Las mediciones del modelo se hacen en el motor local. [Proveedores y gestión de claves](docs/ai-assistant.md)

Para usar **otra aplicación de IA**, deja abierta la herramienta y configura el [servidor MCP por stdio](docs/mcp.md). Si lo necesitas, usa la ruta absoluta a `.venv/bin/nwl-mcp`. Las herramientas predeterminadas permiten inspeccionar, predecir y probar cambios temporales. La opción explícita `--allow-edits` permite aplicar una edición que ya comprobaste y deshacer un cambio realizado por ese cliente. Conecta solo aplicaciones a las que confiarías los prompts, los datos del modelo y los resultados.

```json
{
  "mcpServers": {
    "neural-weight-lab": {
      "command": "nwl-mcp",
      "args": ["--port", "8765"]
    }
  }
}
```

En Codex, copia [skills/neural-weight-lab](skills/neural-weight-lab/SKILL.md) en `~/.codex/skills/`. Luego prueba «Usa $neural-weight-lab para encontrar un peso que cambie esta respuesta. Compara tres valores y prueba dos controles. Conserva el modelo intacto».

## Cómo funciona

En una capa de salida lineal, el logit del token `t` incluye `W[t,j] × h[j]`. Si la entrada a esa capa permanece fija, sustituir el valor `w` por `v` cambia ese logit en `(v − w) × h[j]`. El estudio puede calcular directamente la nueva curva de probabilidad. El redondeo, los embeddings compartidos y las rutas internas no lineales influyen en el resultado. Antes de aplicar un cambio, el estudio comprueba el valor que se guardaría con una ejecución completa del modelo y al terminar restaura el valor anterior. La edición queda vinculada a la sesión y a la revisión del modelo.

- El trabajo de Geva y colaboradores relaciona las salidas de las capas de propagación hacia delante con cambios en el vocabulario. La herramienta muestra la señal de entrada de una coordenada y los cambios observados en los tokens. [Geva et al.](https://aclanthology.org/2022.emnlp-main.3/)
- ROME, CounterFact+ y Hase y colaboradores motivan comprobar una edición con paráfrasis y con prompts no relacionados. Una asociación fuerte puede señalar un peso poco adecuado para editar. [ROME](https://rome.baulab.info/) · [CounterFact+](https://aclanthology.org/2023.findings-acl.733/) · [Hase et al.](https://arxiv.org/abs/2301.04213)
- Distill, LIT y Neuronpedia sirvieron de referencia para diseñar la interfaz. Un peso puede influir en varios comportamientos y su papel medido depende de la entrada. [Distill](https://distill.pub/2018/building-blocks/) · [LIT](https://pair-code.github.io/lit/documentation/ui_guide.html) · [Neuronpedia](https://docs.neuronpedia.org/)

La implementación utiliza FastAPI, PyTorch, Transformers, SafeTensors, NumPy y JavaScript en el navegador. Consulta las fórmulas, la implementación, los límites de evaluación y la documentación de formatos en [Métodos y artículos](docs/methods-and-papers.md). En la [referencia del entorno de trabajo](docs/workbench-reference.md) encontrarás los detalles de la línea de comandos, los protocolos de investigación, el historial de validación y los adaptadores opcionales.

[Contribuir](CONTRIBUTING.md) · [Seguridad](SECURITY.md) · [Historial de cambios](CHANGELOG.md) · [Licencia](LICENSE)
