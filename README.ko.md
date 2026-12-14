![Neural Weight Lab — 가중치 하나를 바꾸고, 답이 어떻게 달라지는지 확인하세요.](docs/images/banner.svg)

[English](README.md) · **한국어** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md)

[![검증](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
[빠른 시작](#빠른-시작) · [모델](#모델-가져오기) · [양자화](#양자화-가중치-변환하기) · [AI와 MCP](#ai-어시스턴트와-함께-실험하기) · [연구 근거](#작동-원리) · [전체 참조 문서](docs/workbench-reference.md)

# Neural Weight Lab

**가중치 하나를 바꾸면 다음 단어가 달라질까요?** 문장을 입력하고 예측된 토큰을 골라 새 값을 시험해 보세요. 가중치 스튜디오에서 모델을 다시 실행해 답이 어떻게 바뀌었는지, 다른 문장에도 영향이 있었는지 확인할 수 있습니다. 확인한 변경 하나를 적용하거나 되돌릴 수 있고, 별도 체크포인트로 내보낼 수도 있습니다. 원본 가중치는 그대로 유지됩니다.

화면 상단의 **언어** 선택기에서 표시 언어를 바꿀 수 있습니다. 처음에는 브라우저 설정을 따르며, 지원하는 언어가 없으면 영어로 표시합니다. 직접 선택한 언어는 브라우저에 저장됩니다. 화면과 AI 어시스턴트는 영어, 한국어, 일본어, 중국어 간체, 스페인어를 지원합니다. 표시 언어를 바꿔도 프롬프트, 목표 토큰, 모델이 생성한 텍스트는 입력하거나 생성한 그대로 표시됩니다.

![가중치를 찾아 0.50을 입력하고, 생성 문장을 비교한 뒤 변경을 적용하고 되돌리는 Chrome 녹화](docs/images/weight-studio.gif)

*로컬 워크벤치에서 녹화했습니다. 학습에 사용된 예제에서 소형 문자 모델의 답을 의도적으로 4에서 6으로 바꾸는 가중치 편집 실험입니다.*

## 빠른 시작

Python 3.11 또는 3.12로 새 가상 환경을 만드세요. 아래에서 소개하는 개발 버전 기능을 사용하려면 저장소를 복제한 폴더에서 실행하세요.

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

Windows PowerShell에서는 `.venv\Scripts\Activate.ps1`로 가상 환경을 활성화합니다. 화면을 구성하는 파일은 Python 패키지에 포함됩니다. 별도 프런트엔드 빌드나 서비스 키 없이 시작할 수 있습니다.

1. [127.0.0.1:8765](http://127.0.0.1:8765/)를 열고 **데모 실행**을 누릅니다. 작은 모델을 로컬에서 한 번 학습하고 첫 실측 예제를 엽니다.
2. 슬라이더를 움직이거나 **바꿔 볼 값**에 `0.50`을 입력하세요. 확률이 가장 높은 토큰과 그 확률을 확인합니다. **문장 이어 보기**를 누르면 변경 전후의 이어지는 문장을 생성합니다.
3. 적용하기 전에 **또 어떤 문장에 영향을 줄까요?**를 확인하세요. **가중치 1개 적용**은 현재 세션에 변경을 반영하고, **이 변경 되돌리기**는 이전 값을 복원합니다. 변경을 보관하려면 **내보내기**를 사용하세요.

`⌘K` 또는 `Ctrl+K`로 **빠른 검색**을 열어 도구나 텐서 이름을 찾으세요. 데모에서 `head.weight[13, 1]`을 붙여 넣고 Enter를 누르면 해당 셀이 선택됩니다. **스튜디오에서 실험**을 누르면 이 값을 바꿔 볼 수 있습니다.

더 넓은 범위를 찾으려면 **실험 도구 → 전체 가중치 검색**을 사용하세요. 저장된 모든 좌표를 검색 범위에 넣고, 근사 추정값과 가중치를 실제로 바꿨을 때의 계산값·실측값을 구분할 수 있습니다. 중단한 작업도 이어갈 수 있습니다. [스튜디오 사용법](docs/why-edit-this-weight.md) · [아틀라스와 CLI](docs/workbench-reference.md#map-every-weight)

## 실제 모델에서 확인한 예

Qwen2.5-1.5B에서 `model.layers.27.mlp.down_proj.weight[752, 6305]`를 0으로 바꾸자, 선택한 한국어 인사말 토큰의 확률이 **73.94%에서 55.35%로** 낮아졌습니다. 순위는 1위를 유지했고, 생성 결과는 세 번째 토큰부터 달라졌습니다. [이 실험 재현하기](docs/why-edit-this-weight.md#run-the-qwen-example-locally)

![Qwen2.5-1.5B에서 내부 가중치 하나를 선택해 측정한 효과와 비교 프롬프트를 보여 주는 화면](docs/images/weight-studio-ko.png)

두 번째 실험에서는 [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67)을 FP16으로 변환했습니다. 목표 토큰은 숫자 `5`였고, `lm_head.weight[20, 85]`를 `-0.0244598388671875`에서 `0.1771240234375`로 바꿨습니다.

| 입력 | 변경 전 1위 토큰 | 재실행 후 1위 토큰 | `5`의 확률 변화 |
| --- | --- | --- | --- |
| What is 2+2? | 4 | 5 | +51.32%p |
| What is 3+3? | 6 | 6 | +0.16%p |

변경을 적용한 뒤 첫 프롬프트에서 `5`가 나왔습니다. 되돌리면 `4`로 돌아왔습니다. 대조 프롬프트에서도 확률 분포가 바뀌었고, 답은 그대로였습니다. 이 결과는 실험에 쓴 형식의 두 프롬프트에 해당합니다. [정확한 입력, 모델 해시, 확률, 적용 및 되돌리기 기록](docs/evidence/qwen-gguf-studio.json)

## 모델 가져오기

**모델 라이브러리 → 모델 찾기 및 다운로드**에서 Hugging Face 모델을 검색할 수 있습니다. 다운로드할 커밋, 파일, 접근 조건, 디스크 사용량을 확인하세요. 진행 상황을 보거나 전송을 취소할 수 있습니다. **이 컴퓨터의 모델**에서는 로컬 체크포인트를 열고, 라이브러리에서 내려받은 모델을 휴지통으로 보내거나 복원할 수 있습니다. 저장소에서 요구할 때만 읽기 토큰을 사용하세요. [Hub 설정과 개인정보 처리](docs/hub.md)

<details>
<summary>Chrome에서 모델 라이브러리 화면 보기</summary>

![워크벤치에서 실제 Hugging Face 모델을 검색한 화면](docs/images/model-library-ko.png)

</details>

단일 파일과 여러 샤드로 구성된 SafeTensors를 살펴볼 수 있습니다. 실행하려면 독립적으로 구동 가능한 호환 텍스트 모델과 해당 토크나이저, 충분한 메모리가 필요합니다. **실행 조건 확인**은 메타데이터를 미리 보여 줍니다. **실행 검사**는 모델을 실제로 한 번 실행합니다. 런타임은 로컬에 설치된 모델 코드를 사용하며 체크포인트의 원격 코드는 실행하지 않습니다.

기본 실행 한도는 **저장된 값 1억 개**입니다. 더 큰 파일의 가중치를 살펴보는 기능은 계속 이용할 수 있습니다. 장비의 메모리가 충분하면 한도를 지정해 다시 실행하세요. 아래 설정은 앞에서 소개한 Qwen 1.5B 실험에 사용합니다.

```sh
nwl serve --models-dir models --device cpu --execution-dtype reference --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

메모리 예산은 크기를 미리 알 수 있는 버퍼를 검사하는 데 쓰입니다. 활성화, 임시 복사본, 운영체제를 위한 여유 용량도 확보하세요. CUDA와 MPS는 각 장치에 대응하는 로컬 PyTorch 설치가 필요합니다. [장치와 정밀도 안내](docs/model-compatibility.md)

**Transformers 아키텍처 70종**에 대해 작은 CPU 실행 테스트 모델을 마련했습니다. GPT-2, Llama, Qwen, Gemma, Mistral, DeepSeek, BLOOM, OLMo, Mamba 등이 포함됩니다. 테스트는 점수 계산, 문장 생성, 가중치 한 개 편집 및 되돌리기를 확인합니다. 내부 가중치 후보 검색과 출력층 수식의 적용 여부는 모델의 실제 구조에 따라 달라집니다. 사전 학습된 실제 크기의 체크포인트에는 추가 요건이 있을 수 있습니다. [모델 계열 검증표](docs/model-families.md) · [MoE 전문가 탐색](docs/expert-workbench.md)

## 양자화 가중치 변환하기

**모델 변환**을 열고 저장 형식과 필요한 디스크 용량을 확인합니다. FP16 또는 FP32를 선택한 뒤 새 SafeTensors 폴더를 여세요. 변환은 저장된 양자화 코드와 스케일로 표현된 가중치를 복원합니다. 양자화하면서 손실된 원래 값은 복구할 수 없습니다. 이후 편집과 측정은 모두 변환한 사본에서 이뤄집니다.

| 입력 | 지원하는 변환 범위 |
| --- | --- |
| [GGUF](docs/gguf.md) | Q4_K, Q5_K, Q8_0, IQ4_NL 등 지원 인코딩으로 구성된 단일 리틀 엔디언 v2/v3 파일. 호환되는 Llama, Qwen2, Qwen3 구조는 모델 실행도 가능합니다. 디코딩할 수 있는 다른 구조는 가중치를 살펴볼 수 있습니다. |
| [AWQ, GPTQ, MLX](docs/packed-import.md) | AutoAWQ GEMM 4비트, GPTQ v1/v2 2·3·4·8비트, MLX 아핀 그룹 양자화 |
| [스케일을 사용하는 형식](docs/scaled-import.md) | 지원되는 FP8 E4M3/E5M2, FBGEMM FP8, compressed-tensors 8비트 가중치, bitsandbytes INT8·NF4·FP4 형식 |

정확한 값 복원에는 패킹 방식과 스케일 메타데이터가 필요합니다. 미리보기에서 지원하지 않는 변형을 확인할 수 있습니다. 가중치를 부동소수점으로 풀어 쓰면 다운로드한 파일보다 저장 공간이 훨씬 많이 들 수 있습니다. [변환 API와 제한](docs/conversions.md)

## AI 어시스턴트와 함께 실험하기

**스튜디오에서** **AI로 실험 설계**를 사용하면 목표에 맞는 프롬프트 초안을 받아 직접 수정할 수 있습니다. 모델에서 결과를 확인한 뒤에는 **AI로 결과 해석**으로 확률 변화를 해석하는 데 도움을 받을 수 있습니다. OpenAI, Anthropic, Gemini 또는 로컬 OpenAI 호환 엔드포인트를 선택합니다. 전송하기 전에 보낼 JSON과 목적지를 미리 확인하세요. 결과 해석을 요청하면 기본적으로 측정 방식, 텐서 이름, 좌표, 가중치 값과 측정 수치를 보냅니다. 프롬프트와 생성 문장은 직접 선택할 때만 포함합니다. 클라우드 호출에는 요금이 발생할 수 있습니다. 모델 측정은 로컬 런타임에서 수행합니다. [공급자와 키 처리 방식](docs/ai-assistant.md)

**다른 AI 호스트에서** 이용하려면 워크벤치를 실행한 상태에서 [stdio MCP 서버](docs/mcp.md)를 설정하세요. 필요한 경우 `.venv/bin/nwl-mcp`의 절대 경로를 사용합니다. 기본 도구로 모델 살펴보기, 예측, 임시 가중치 실험을 할 수 있습니다. `--allow-edits`를 지정하면 확인한 미리보기의 변경을 저장하고, 해당 연결에서 적용한 변경을 되돌릴 수 있습니다. 프롬프트, 모델 데이터, 측정 결과를 맡길 수 있는 호스트만 연결하세요.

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

Codex에서는 [skills/neural-weight-lab](skills/neural-weight-lab/SKILL.md)을 `~/.codex/skills/`에 복사하세요. 그런 다음 이렇게 요청해 보세요. “$neural-weight-lab을 사용해서 이 답을 바꾸는 가중치를 찾아줘. 값 세 개를 비교하고 대조 입력 두 개에서 시험해 줘. 모델에는 변경을 적용하지 마.”

## 작동 원리

선형 출력층에서 토큰 `t`의 로짓에는 `W[t,j] × h[j]`가 기여합니다. 출력층의 입력이 그대로일 때 가중치 `w`를 `v`로 바꾸면 로짓은 `(v − w) × h[j]`만큼 변합니다. 스튜디오는 이 수식으로 확률 곡선을 바로 갱신할 수 있습니다. 연산 중 반올림, 입력 임베딩과 출력층의 가중치 공유, 모델 내부의 비선형 경로에 따라 계산 가능한 범위가 달라집니다. 적용 전에는 실제 저장될 값으로 전체 모델을 다시 실행해 결과를 확인하고 기존 값을 복원합니다. 확인한 변경은 해당 세션 및 모델 리비전에 연결됩니다.

- [Geva 등](https://aclanthology.org/2022.emnlp-main.3/)은 피드포워드 층의 출력과 어휘별 예측 변화의 관계를 살펴봤습니다. 워크벤치에서는 가중치의 좌표, 해당 위치에서 읽는 입력 신호, 실측한 토큰 변화를 함께 볼 수 있습니다.
- [ROME](https://rome.baulab.info/), [CounterFact+](https://aclanthology.org/2023.findings-acl.733/), [Hase 등](https://arxiv.org/abs/2301.04213)은 같은 내용을 다르게 표현한 프롬프트와 관련 없는 프롬프트에서도 편집 결과를 확인할 근거를 제공합니다. 관찰된 연관성이 강하더라도 그 위치를 편집했을 때 원하는 결과가 나오지 않을 수 있습니다.
- [Distill](https://distill.pub/2018/building-blocks/), [LIT](https://pair-code.github.io/lit/documentation/ui_guide.html), [Neuronpedia](https://docs.neuronpedia.org/)를 참고해 화면의 상호작용을 설계했습니다. 가중치 하나는 여러 행동에 영향을 줄 수 있고, 실험에서 드러나는 역할도 입력에 따라 달라집니다.

워크벤치는 FastAPI, PyTorch, Transformers, SafeTensors, NumPy와 브라우저 JavaScript로 구현했습니다. 수식, 구현 코드, 평가의 적용 범위, 형식별 근거는 [방법과 참고 논문](docs/methods-and-papers.md)을 보세요. 상세 CLI, 연구 절차, 검증 기록, 선택형 어댑터는 [워크벤치 참조 문서](docs/workbench-reference.md)에 정리했습니다.

[기여 안내](CONTRIBUTING.md) · [보안](SECURITY.md) · [변경 이력](CHANGELOG.md) · [라이선스](LICENSE)
