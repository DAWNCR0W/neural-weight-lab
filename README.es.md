![Neural Weight Lab. Edita un peso y observa cómo cambia la respuesta.](docs/images/banner-es.svg)

[Inglés](README.md) · [Coreano](README.ko.md) · [Japonés](README.ja.md) · [Chino simplificado](README.zh-CN.md) · **Español**

[Inicio rápido](#inicio-rápido) · [Modelos](#cargar-un-modelo) · [Cuantización](#convertir-pesos-cuantizados) · [IA y MCP](#trabajar-con-un-asistente-de-ia) · [Investigación](#cómo-funciona) · [Referencia completa](docs/workbench-reference.md)

# Neural Weight Lab

Elige un token, cambia un peso y observa qué predice el modelo. **Antes de aplicar el cambio, comprueba cómo afecta a otras entradas.** Puedes deshacerlo en la misma sesión o guardar una copia del modelo. El archivo original se conserva.

![Demostración en español. Se localiza un peso, se prueba el valor 0.50, se comparan las continuaciones y se aplica y deshace el cambio.](docs/images/weight-studio-es.gif)

*En la demo cambiamos a propósito la respuesta de `2 + 2` de `4` a `6`. El pequeño modelo de caracteres ya había visto este ejercicio durante el entrenamiento.*

## Inicio rápido

Clona el repositorio y usa Python 3.11 o 3.12 para instalar Neural Weight Lab en un entorno virtual nuevo.

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

En Windows PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`. La interfaz viene incluida en el paquete de Python y funciona sin compilar el frontend por separado ni introducir una clave de servicio.

1. Abre [127.0.0.1:8765](http://127.0.0.1:8765/?lang=es) y pulsa **Probar la demo**. La primera vez se entrena un modelo pequeño en tu equipo y se abre el primer ensayo con mediciones.
2. Mueve el control deslizante o escribe `0.50` en **Valor de prueba**. Observa qué token queda primero y con qué probabilidad. **Comparar texto** genera las continuaciones de ambas versiones.
3. Revisa **¿A qué otras entradas afecta?** antes de aplicar la edición. **Aplicar un peso** cambia el valor en la sesión actual. **Deshacer este cambio** recupera el valor anterior. Usa **Exportar** para conservar tus cambios.

En **Introducir valores para comparar**, prueba hasta ocho números como `-1 -0.5 0 0.5 1`. **Descargar resultados** guarda los textos y las mediciones en JSON. Con **Abrir prueba** puedes revisar el archivo y volver a medir el valor seleccionado sin aplicarlo.

El enlace abre la interfaz en español. El menú del globo terráqueo guarda el idioma que elijas en este navegador. **Automático** usa el idioma del navegador. Al cambiar de idioma se conservan tus entradas y los resultados medidos.

Abre **Búsqueda rápida** con `⌘K` o `Ctrl+K`. Busca una herramienta o un tensor por su nombre. En la demo, pega `head.weight[13, 1]` y pulsa Intro para seleccionar esa celda. Elige **Probar en el estudio** para cambiar su valor.

Para buscar en todo el modelo, el **Atlas de pesos** de **Experimentos** puede indexar cada coordenada almacenada, distinguir las estimaciones de las intervenciones finitas y reanudar un análisis parcial. [Guía del estudio de pesos](docs/why-edit-this-weight.md) · [Atlas y línea de comandos](docs/workbench-reference.md#map-every-weight)

## Ejemplo

Al escribir `1 semana = ` en **Qwen2.5-1.5B**, el dígito más probable era `7`. Al cambiar `model.embed_tokens.weight[23, 1163]` de `-0.044189453125` a `-1.0078125`, la probabilidad de `8` pasó **del 0,83 % al 42,23 %** y se convirtió en la primera opción.

![El estudio de pesos en español muestra las predicciones de Qwen2.5-1.5B antes y después de cambiar un peso](docs/images/weight-studio-es.png)

La respuesta a `3 + 4 = ` siguió siendo `7`. La primera opción se mantuvo en las tres entradas de control, aunque la probabilidad de `8` aumentó hasta 21,46 puntos porcentuales. Estos resultados corresponden a las cuatro entradas de esta prueba.

Con Qwen2.5-1.5B abierto, elige **Días de la semana** en el estudio de pesos o [ejecuta la prueba en español en tu equipo](http://127.0.0.1:8765/?lang=es#studio-example). El cambio solo se conserva si lo aplicas. [Cuatro entradas y probabilidades medidas](docs/evidence/qwen-week-es.json)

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

Las pruebas en CPU incluyen modelos pequeños de **90 arquitecturas de Transformers**, entre ellas GPT-2, Llama, Qwen3.5, Qwen4, Gemma 4, Mistral, DeepSeek, BLOOM, OLMo y Mamba. Las pruebas comprueban las puntuaciones, la generación y la edición y restauración de un solo peso. La búsqueda de candidatos internos y las fórmulas de la capa de salida dependen de la estructura del modelo. Un modelo preentrenado de tamaño completo puede tener requisitos adicionales. [Matriz de familias de modelos](docs/model-families.md) · [Navegación de expertos en modelos MoE](docs/expert-workbench.md)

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

[Contribuir](CONTRIBUTING.md) · [Seguridad](SECURITY.md) · [Historial de cambios](CHANGELOG.md) · [Licencia](LICENSE) · [Compilación y pruebas](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
