![Neural Weight Lab：修改一个权重，查看回答如何变化](docs/images/banner.svg)

[English](README.md) · [한국어](README.ko.md) · [日本語](README.ja.md) · **简体中文** · [Español](README.es.md)

[![验证状态](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
[快速开始](#快速开始) · [导入模型](#导入模型) · [量化转换](#转换量化权重) · [AI 和 MCP](#使用-ai-助手) · [原理和研究](#工作原理) · [完整参考](docs/workbench-reference.md)

# Neural Weight Lab

在顶部栏选择语言。工作台首次打开时使用浏览器的首选受支持语言，并记住后续选择。界面和 AI 助手支持英语、韩语、日语、简体中文和西班牙语。切换语言会保留你输入的提示词以及模型的词元（token）数据。

**哪个权重会改变模型生成的下一个词？** 选一句话，点击一个预测词元，再试一个新的权重值。权重工作台会重新运行模型，显示新的回答，并检查其他提示词受到的影响。你可以应用经过测量的单项修改、撤销修改，或另行导出一个模型检查点。原始权重保持不变。

![Chrome 实录：查找权重，输入 0.50，对比生成文本，应用并撤销一项修改](docs/images/weight-studio.gif)

*录像来自本地工作台。演示使用一个微型字符模型，将一个熟悉问题的答案从 4 改为 6。这是在训练样本上演示一次权重修改。*

## 快速开始

使用 Python 3.11 或 3.12，并新建一个虚拟环境。请从克隆的仓库运行，以使用本文展示的开发版功能。

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

在 Windows PowerShell 中，使用 `.venv\Scripts\Activate.ps1` 激活环境。Python 软件包自带界面，安装后即可使用，无需另行构建前端或配置服务密钥。

1. 打开 [127.0.0.1:8765](http://127.0.0.1:8765/)，点击 **运行演示**。工作台会在本地训练一次微型模型，并打开第一项已有测量结果的实验。
2. 拖动滑块，或在 **试验值** 中输入 `0.50`。查看排名第一的词元及其概率。点击 **对比续写文本**，生成修改前后的两段续写。
3. 应用修改前，查看 **还有哪些输入受影响？**。点击 **应用一个权重**，将改动应用到当前会话。**撤销此修改** 可恢复原值。要保留修改，请用 **导出**。

按 `⌘K` 或 `Ctrl+K` 打开 **快速搜索**，输入工具或张量名称。在演示模型中，粘贴 `head.weight[13, 1]` 并按 Enter 即可选中对应的单元格。点击 **在工作台中试验** 即可尝试修改该值。

如果需要扩大搜索范围，可在 **实验 → 权重图谱** 中为保存的每个权重坐标建立索引，区分估计值和有限幅度的干预结果，并从中断处继续分析。[工作台使用指南](docs/why-edit-this-weight.md) · [权重图谱与命令行](docs/workbench-reference.md#map-every-weight)

## 实测示例

在 Qwen2.5-1.5B 中，将 `model.layers.27.mlp.down_proj.weight[752, 6305]` 设为零后，选中的韩语问候语词元的概率从 **73.94% 降至 55.35%**。这个词元仍排在第一位，生成文本从第三个词元起出现差异。[复现这项实验](docs/why-edit-this-weight.md#run-the-qwen-example-locally)

![Qwen2.5-1.5B 实测画面，展示一个内部标量、测得的影响和对照提示词](docs/images/weight-studio-zh-CN.png)

另一项实验使用了转为 FP16 的 [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67)。我们将 `lm_head.weight[20, 85]` 从 `-0.0244598388671875` 改为 `0.1771240234375`，将数字 `5` 作为目标。

| 输入 | 修改前排名第一的词元 | 重新运行后排名第一的词元 | 数字 5 的概率变化 |
| --- | --- | --- | --- |
| What is 2+2? | 4 | 5 | +51.32 个百分点 |
| What is 3+3? | 6 | 6 | +0.16 个百分点 |

应用修改后，第一个提示词的回答变为 `5`。撤销后，恢复为 `4`。作为对照的第二个提示词仍得到了原来的回答，其概率分布也发生了变化。这些观测对应上面两个按模型格式处理的提示词。[完整输入、模型哈希、概率及应用和撤销记录](docs/evidence/qwen-gguf-studio.json)

## 导入模型

通过 **模型库 → 查找并下载** 在 Hugging Face 上查找模型。下载前可以查看锁定的提交版本、选中的文件、访问要求和磁盘用量。传输过程中可以查看进度或取消。**本机模型** 可以打开本地检查点，也可以将工作台管理的下载移入回收站，再从回收站恢复。只有模型仓库要求身份验证时才需要使用只读令牌。[Hugging Face 设置与隐私](docs/hub.md)

<details>
<summary>查看模型库在 Chrome 中的界面</summary>

![在工作台中搜索 Hugging Face 模型的实际画面](docs/images/model-library-zh-CN.png)

</details>

工作台可以查看单文件及分片 SafeTensors。要实际运行，还需要兼容且完整的文本模型、它的分词器，以及足够的内存。**检查运行条件** 会预览元数据。**验证运行** 会实际进行一次前向计算。运行时使用已安装的模型代码，并禁止执行检查点带来的远程代码。

默认最多可运行包含 **1 亿个已存储数值** 的模型。超出上限的文件仍可浏览。如果机器有足够资源，可指定更高上限后重启。下面的命令可运行前面示例中的 Qwen 1.5B。

```sh
nwl serve --models-dir models --device cpu --execution-dtype reference --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

内存预算会检查已知的缓冲区。请为激活值、临时副本和操作系统留出空间。使用 CUDA 和 MPS 需要在本机安装兼容的 PyTorch。[设备与精度指南](docs/model-compatibility.md)

**70 种 Transformers 架构**配有用于 CPU 实测的小型测试模型，包括 GPT-2、Llama、Qwen、Gemma、Mistral、DeepSeek、BLOOM、OLMo 和 Mamba。测试覆盖评分、生成、单个标量的修改和撤销。模型内部的候选权重搜索和输出计算公式取决于实际布局。完整的预训练检查点可能有额外要求。[模型架构支持表](docs/model-families.md) · [MoE 专家浏览](docs/expert-workbench.md)

## 转换量化权重

打开 **转换模型**。检查模型布局和所需磁盘空间，选择 FP16 或 FP32，然后打开新生成的 SafeTensors 文件夹。转换会根据已存储的编码和缩放因子重建权重。量化期间丢失的原始数值无法恢复。之后的修改和测量都使用转换后的副本。

| 输入格式 | 支持情况 |
| --- | --- |
| [GGUF](docs/gguf.md) | 支持采用 Q4_K、Q5_K、Q8_0、IQ4_NL 等编码的单个小端序 v2/v3 文件。兼容布局的 Llama、Qwen2 和 Qwen3 也可运行。其他可解码的布局可以查看。 |
| [AWQ、GPTQ、MLX](docs/packed-import.md) | 支持 AutoAWQ GEMM 4 位、GPTQ v1/v2 2/3/4/8 位，以及 MLX 分组仿射量化。 |
| [带缩放因子的格式](docs/scaled-import.md) | 支持符合要求的 FP8 E4M3/E5M2、FBGEMM FP8、compressed-tensors 8 位权重，以及 bitsandbytes INT8、NF4 和 FP4 布局。 |

转换依赖具体的打包方式和缩放元数据。预览会指出不支持的变体。转换出的稠密权重文件可能比原始下载文件大得多。[转换 API 与限制](docs/conversions.md)

## 使用 AI 助手

**在权重工作台中**，点击 **用 AI 设计实验**，将实验目标转成可编辑的提示词。实际运行模型之后，可以点击 **用 AI 解读结果**，帮助理解概率变化。支持 OpenAI、Anthropic、Gemini 和本地兼容 OpenAI API 的服务。发送前可以预览将提交的 JSON 和目标地址。解读请求默认包含测量方法、张量名称、坐标、权重值和测量结果。仅在你选择包含文本时，才会发送提示词和生成的内容。调用云服务可能产生费用。模型测量由本地运行时完成。[服务提供商与密钥处理](docs/ai-assistant.md)

**接入其他 AI 客户端时**，保持工作台运行，再配置 [stdio MCP 服务](docs/mcp.md)。必要时请使用 `.venv/bin/nwl-mcp` 的绝对路径。默认工具支持查看模型、预测和临时试验。显式传入 `--allow-edits` 后，可应用通过检查的预览修改，也可以撤销由该客户端应用的修改。请只连接你信任且允许接触提示词、模型数据和结果的客户端。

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

如需在 Codex 中使用，请将 [skills/neural-weight-lab](skills/neural-weight-lab/SKILL.md) 复制到 `~/.codex/skills/`。之后可以试着输入“用 $neural-weight-lab 找出一个能改变这条回答的权重。对比三个值，用两个对照提示词做测试。请保留模型的当前值。”

## 工作原理

在线性输出层，词元 `t` 的 logit 包含 `W[t,j] × h[j]` 这一项。如果该层的输入保持固定，把单个权重从 `w` 换成 `v`，这个 logit 会改变 `(v − w) × h[j]`。工作台可以据此直接更新概率曲线。计算还要考虑舍入误差、共享嵌入和模型内部的非线性运算。应用修改前，工作台会用实际可存储的替换值运行完整模型进行检查，随后撤销这次临时修改。正式修改只适用于当前会话和对应的模型版本。

- [Geva 等人](https://aclanthology.org/2022.emnlp-main.3/)研究了前馈层的输出如何改变词表中各词元的预测结果。工作台将权重坐标、对应的输入信号和观测到的词元变化放在一起展示。
- [ROME](https://rome.baulab.info/)、[CounterFact+](https://aclanthology.org/2023.findings-acl.733/)和 [Hase 等人](https://arxiv.org/abs/2301.04213)的研究启发了工作台用同义改写和无关提示词来检验拟议的修改。关联性很强的权重也可能不适合直接修改。
- [Distill](https://distill.pub/2018/building-blocks/)、[LIT](https://pair-code.github.io/lit/documentation/ui_guide.html) 和 [Neuronpedia](https://docs.neuronpedia.org/)为交互设计提供了参考。单个标量可以影响多种行为，测得的作用取决于模型输入。

本项目使用 FastAPI、PyTorch、Transformers、SafeTensors、NumPy 和浏览器 JavaScript 实现。[方法与论文](docs/methods-and-papers.md)介绍计算公式、相关实现、评估限制和格式资料。[工作台完整参考](docs/workbench-reference.md)整理了详细的命令行用法、研究流程、验证记录和可选适配器。

[参与贡献](CONTRIBUTING.md) · [安全](SECURITY.md) · [更新日志](CHANGELOG.md) · [许可证](LICENSE)
