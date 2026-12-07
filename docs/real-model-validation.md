# 공개 사전 학습 모델에서 실행한 검증

2026-12-07에 **HuggingFaceTB/SmolLM2-135M-Instruct**의 실제 사전 학습 체크포인트로 로드, 생성, 편집 비교, 방향별 분석, activation patching, SAE 학습·평가를 실행했습니다. 아래 수치는 이 한 번의 CPU 통합 실행에서 측정한 값입니다. 모델 품질 벤치마크나 GPU 성능 비교 결과가 아닙니다.

## 체크포인트와 환경

모델과 라이선스는 [공식 모델 카드](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), 파일 구성은 [공식 파일 목록](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)에서 확인했습니다.

| 항목 | 사용한 값 |
|---|---|
| 모델 | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| 고정 revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| 모델 라이선스 | Apache-2.0 |
| 실제 체크포인트 | BF16, 272개 텐서, 134,515,008개 파라미터 |
| 가중치 파일 크기 | 269,060,552 bytes |
| 설정·토크나이저 포함 다운로드 | 8개 파일, 272,437,573 bytes |
| 가중치 SHA-256 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| 실행 | CPU, float32 참조 연산, intra/inter-op thread 각각 2 |
| Python / PyTorch | 3.12.16 / 2.15.0+cpu |
| Transformers / NumPy | 4.57.6 / 2.3.5 |
| 런타임 설정 | `NWL_MAX_RUNTIME_PARAMETERS=150000000`, `NWL_MEMORY_BUDGET_MB=2048` |

다운로드한 가중치 해시는 해당 revision의 Hugging Face 파일 메타데이터에 기록된 LFS object SHA-256과 일치했습니다. `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `merges.txt`, `vocab.json`만 받았습니다. 체크포인트와 SAE 가중치는 코드 저장소에 포함하지 않았습니다. 모델 실행은 `trust_remote_code=False`, `local_files_only=True`이며 다운로드 후에는 offline 환경 변수를 사용했습니다.

## 실제 관측 결과

### 생성과 편집 전후 비교

공식 토크나이저의 chat template에 `What is the capital of France? Answer with only the city name.`을 넣고 최대 24토큰 greedy 생성을 실행했습니다. 실제 출력은 다음과 같았고 EOS를 포함하여 8토큰을 생성했습니다.

```text
The capital of France is Paris.
```

별도 두 입력을 `holdout` split으로 지정해 `model.norm.weight[0]`에 `+0.05`를 요청한 편집 전후를 비교했습니다. BF16 저장 dtype의 반올림 후 `1.7578125 → 1.8046875`, 실제 변화량 `+0.046875`를 평가한 뒤 Undo했습니다. 비교는 greedy 최대 12토큰, newline stop, bootstrap 100회, seed 1729로 고정했습니다.

| 합성 입력의 핵심 질문 | 짧은 정답 reference | 편집 전후 실제 생성 — 동일 |
|---|---|---|
| 독일의 수도 | `Berlin` | `The capital of Germany is Berlin.` |
| two plus two | `4` | `Two plus two is a classic arithmetic operation that can be expressed` |

두 번째 출력은 설정한 12토큰에 도달해 종료되었습니다. 정답 길이를 이용해 생성 길이를 맞추거나 유리한 문자열만 추출하지 않았습니다.

| 지표 | 원본 | 편집 후 | 차이 |
|---|---:|---:|---:|
| 목표 토큰 평균 로그확률 | -7.171186924 | -7.169119239 | +0.002067685 |
| Exact match | 0 | 0 | 0 |
| Normalized exact match | 0 | 0 | 0 |
| 공백 토큰 F1 | 0 | 0 | 0 |

여기서 F1은 공백 기준이며 문장 부호를 보존합니다. 따라서 `Berlin.`과 `Berlin`을 같은 토큰으로 간주하지 않습니다. 이 결과는 **미분 가능한 로그확률이 좋아져도, 지정한 자유 생성 지표는 개선되지 않을 수 있음**을 실제 모델에서 보여주는 통합 사례입니다. 두 개의 예제와 임의 좌표 하나로 일반 능력 향상이나 보존을 추정하지 않습니다. 이 문서의 holdout은 해당 편집 방향을 학습하는 데이터가 아니라는 의미이며 모델 사전 학습 데이터에 없었다는 검증은 아닙니다.

### 방향별 민감도

같은 두 예제에서 `model.norm.weight[0]`의 양의 단위 방향을 사용했습니다. 요청한 probe는 `±0.02`, test step은 `+0.04`입니다.

| 항목 | 실측/계산 결과 |
|---|---:|
| BF16 반올림 후 probe 길이 | ±0.0234375 |
| BF16 반올림 후 test step 길이 | +0.0390625 |
| 방향 미분 근사 | 0.04418182373 |
| 방향 곡률 근사 | -0.002821180556 |
| 2차 예측 점수 변화 | +0.001723700100 |
| 실제 점수 변화 | +0.001723647118 |
| 이 실험에서의 절대 예측 오차 | 0.000000052982 |

단일 좌표여서 dtype 반올림 후에도 방향 이탈은 0이었습니다. 이 작은 오차가 다른 좌표·입력·큰 변경에서의 예측 정확도를 보장하지는 않습니다.

### Activation patching

- clean prompt: `The capital of France is`
- corrupt prompt: `The capital of Germany is`
- 목표: ` Paris`
- module: `model.layers.0.mlp`
- 바꾼 feature index: `[0, 1, 2, 3]`
- clean/corrupt의 마지막 prompt token index: 각각 4, activation width: 576

| 점수 | 결과 |
|---|---:|
| Clean | -0.756457329 |
| Corrupt | -7.574081898 |
| Patched | -7.575792313 |
| Patched − corrupt | -0.001710415 |
| 정규화 recovery | -0.0002508814 |

이 선택에서는 회복이 관측되지 않았습니다. 음수 recovery를 0으로 잘라 성공처럼 보이게 하지 않았고, 특정 사실 회로를 찾았다고 해석하지 않았습니다. 개입 뒤 활성화 hook은 모두 제거되었습니다.

### 작은 SAE의 실패 범위도 측정

같은 `model.layers.0.mlp`의 마지막 prompt 위치 activation에서 **학습 예제 2개, holdout 2개**, feature 8개, 25 step, L1 0.01, seed 1729로 작은 reference ReLU SAE를 학습했습니다.

| 데이터 | Prompt → target |
|---|---|
| 학습 1 | `The sky above the garden is` → ` blue` |
| 학습 2 | `A glass of water is` → ` clear` |
| Holdout 1 | `The grass in the field is` → ` green` |
| Holdout 2 | `A ripe banana is` → ` yellow` |

| 지표 | 학습 | Holdout |
|---|---:|---:|
| MSE | 0.001803283 | 0.035971796 |
| 상대 제곱 재구성 오차 | 0.103570103 | 0.862495303 |
| 샘플당 평균 활성 feature 수 | 4.0 | 3.5 |
| 해당 샘플에서 비활성 feature 수 | 0 | 1 |

Holdout activation을 SAE 재구성값으로 교체했을 때 평균 목표 점수 변화는 **-0.031466126**, 가장 나쁜 예제의 변화는 **-0.076794147**이었습니다. feature 0을 residual 보존 방식으로 제거했을 때 평균 변화는 **-0.000297189**였습니다.

이 작은 학습에서는 holdout 재구성이 좋지 않았고 행동 손실도 존재했습니다. 학습 오차만 보고 의미 있는 feature를 얻었다고 해석하지 않습니다. 결과는 model identity·layer·shape에 묶인 SAE 파일을 실제 사전 학습 모델에 학습·적용·재평가하는 경로가 동작한다는 근거입니다.

## 실행 비용과 복구 확인

| 구간 | 관측 wall time |
|---|---:|
| 8개 파일 다운로드 | 54.941초 |
| 모델 로드 | 6.300초 |
| 첫 생성 | 1.111초 |
| 방향별 실험 | 1.005초 |
| 원본/편집 holdout 비교 | 6.171초 |
| Activation patching | 0.256초 |
| SAE 학습 및 holdout replacement 측정 | 0.564초 |
| SAE 다시 로드·feature 개입 평가 | 0.523초 |
| 검증 전체 — 다운로드 제외, 해시·추가 복구 검사 포함 | 17.852초 |

해당 프로세스에서 측정한 peak RSS는 **1,572,626,432 bytes**였습니다. 이는 import, 로딩 및 모든 검증 단계를 포함한 Linux 프로세스 관측값이며 `resource_estimate`의 보장값이 아닙니다. 공유된 실행 환경의 CPU 벽시계 시간으로, 사용자 PC나 GPU에서 같은 수치가 나온다고 추정하지 않습니다.

마지막에 다음을 확인했습니다.

- SafeTensors 파일 SHA-256: 실행 전후 동일.
- Workspace에 남은 edit 수: 0.
- 편집한 좌표의 값과 기준 평가 점수: 정확히 복구.
- 수정과 Undo가 감사 이력에 남아 revision은 0 → 1 → 2로 증가. 이력을 지워 원래 세션처럼 위장하지 않음.
- 남아 있는 forward hook / pre-hook: 0.

## 재현 절차

먼저 저장소에서 `python -m pip install -e ".[research]"`를 실행합니다. 아래 다운로드는 **앱 저장소 밖의 `../nwl-validation-models`**에 고정 revision의 허용 파일만 저장합니다.

```python
from pathlib import Path
from urllib.request import urlopen
import hashlib

model_dir = Path("../nwl-validation-models/SmolLM2-135M-Instruct").resolve()
model_dir.mkdir(parents=True, exist_ok=True)
revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
files = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
    "merges.txt", "vocab.json", "model.safetensors",
]
for name in files:
    target = model_dir / name
    if target.exists():
        raise FileExistsError(f"Use a fresh destination: {target}")
    url = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/{revision}/{name}"
    with urlopen(url, timeout=30) as source, target.open("xb") as output:
        size = 0
        for chunk in iter(lambda: source.read(1_048_576), b""):
            size += len(chunk)
            if size > 300_000_000:
                raise ValueError("Download exceeds validation limit")
            output.write(chunk)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()

assert sha256(model_dir / "model.safetensors") == (
    "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
)
```

이어서 새 Python 프로세스에서 다음을 실행합니다. 다른 PyTorch 작업을 시작하기 전에 thread 수를 지정합니다. SAE destination은 아직 존재하지 않는 경로여야 합니다.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os

os.environ.update(
    NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="150000000",
    NWL_MEMORY_BUDGET_MB="2048", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
)
import torch
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace
from neural_weight_lab.evaluation import compare_evaluation
from neural_weight_lab.interpretability import activation_patch, train_sae, evaluate_sae

torch.set_num_threads(2)
torch.set_num_interop_threads(2)
model_dir = Path("../nwl-validation-models/SmolLM2-135M-Instruct").resolve()
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()

source_hash = sha256(model_dir / "model.safetensors")
workspace = TensorWorkspace(model_dir)
runtime = ResearchRuntime(workspace)
try:
    runtime._ensure_model()
    def chat(text):
        return runtime.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    print(runtime.predict(chat(
        "What is the capital of France? Answer with only the city name."
    ), max_new_tokens=24))
    data = [
        {"id": "de-capital", "split": "holdout", "group": "geography",
         "prompt": chat("What is the capital of Germany? Answer with only the city name."),
         "target": "Berlin"},
        {"id": "two-plus-two", "split": "holdout", "group": "arithmetic",
         "prompt": chat("What is two plus two? Answer with only the number."),
         "target": "4"},
    ]
    examples = [{k: row[k] for k in ("prompt", "target", "group")} for row in data]
    baseline_score = runtime.evaluate(examples)["mean_score"]
    print(runtime.directional_sensitivity(
        examples, "model.norm.weight", [{"indices": [0], "direction": 1.0}],
        step_size=0.04, probe_size=0.02,
    ))
    old = float(workspace.read_tensor("model.norm.weight")[0])
    workspace.edit("model.norm.weight", [0], old + 0.05, expected_revision=workspace.revision)
    try:
        print(compare_evaluation(runtime, data, max_new_tokens=12,
                                 stop=["\n"], bootstrap_samples=100, seed=1729))
    finally:
        workspace.undo()
    print(activation_patch(
        runtime, "The capital of France is", "The capital of Germany is", " Paris",
        "model.layers.0.mlp", features=[0, 1, 2, 3],
    ))
    training = [
        {"prompt": "The sky above the garden is", "target": " blue"},
        {"prompt": "A glass of water is", "target": " clear"},
    ]
    heldout = [
        {"prompt": "The grass in the field is", "target": " green"},
        {"prompt": "A ripe banana is", "target": " yellow"},
    ]
    with TemporaryDirectory(prefix="nwl-sae-") as temp:
        destination = Path(temp) / "dictionary"
        print(train_sae(runtime, "model.layers.0.mlp", training, heldout,
                        destination, n_features=8, steps=25, l1=0.01, seed=1729))
        print(evaluate_sae(runtime, destination, heldout,
                           feature_index=0, feature_scale=0))
    assert workspace.summary()["edits"] == 0
    assert float(workspace.read_tensor("model.norm.weight")[0]) == old
    assert runtime.evaluate(examples)["mean_score"] == baseline_score
    assert sha256(model_dir / "model.safetensors") == source_hash
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for module in runtime.model.modules())
finally:
    workspace.close()
```

환경과 라이브러리 버전이 달라지면 소수점 수치나 생성 결과가 달라질 수 있습니다. 이 검증은 위 고정 revision과 실제 측정 환경에 해당하는 기록입니다.
