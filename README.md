# Neural Weight Lab

**가중치를 읽고 수정한 뒤, 그 효과를 실제 모델에서 측정하는 로컬 연구 도구.**

SafeTensors 편집기, 실제 성능 비교, 활성화 패칭, 희소 자동인코더(SAE), 조건부 편집 제안과 실험 기록을 한 화면에 연결했습니다. Python 서버와 정적 웹 UI로 구성되어 별도 프런트엔드 빌드나 클라우드 계정이 필요하지 않습니다.

> **v0.3.0의 범위**: 가중치 편집, 공개 데이터 평가, 누적 편집의 간섭 측정, 외부 SAE의 명시적 변환을 연결하는 연구 워크벤치입니다. 모든 가중치의 의미를 해독하거나, 모든 입력에서 다른 능력의 보존을 보장하지는 않습니다. 화면의 분석값은 실제 계산 결과이며, 검증하지 않은 의미 라벨·성능 향상률은 만들지 않습니다.

## v0.3의 새로운 연구 흐름

| 연구 질문 | 새 기능 | 결과를 해석할 범위 |
|---|---|---|
| 실제 객관식 문제의 답이 개선됐나? | 조건부 선택지 로그확률, 합·문자·토큰 정규화 점수, 정답률·gold margin·정답 변경·paired bootstrap | 모델 revision과 고정한 데이터·전처리·정규화에 대한 결과 |
| 편집을 이어가면 앞의 성공을 잊나? | 고정 계획의 최대 8단계 캠페인, 이전 목표 점수 행렬, 누적 보존 검사, 마지막 후보의 최종 감사 | 사용한 유한 표본의 간섭 측정; 최종 감사를 보고 재탐색하지 않음 |
| 공개 SAE를 직접 확인할 수 있나? | 명시적 SAELens standard/ReLU F32 변환, 출처·가중치 해시, 수식 대응, 재구성·출력 변화·잔차 보존 개입 | 제한된 포맷과 사용자가 지정한 모듈의 차원 검사; 학습 중복·원래 프레임워크와의 동등성은 별도 |

ARC importer는 공식 revision과 선택 seed를 기록합니다. 과학적 의미가 다른 `Rr`/`rr`, `mW`/`MW`는 구분하고 실제 토큰이 동일한 선택지는 거부합니다. 모델·벤치마크의 자동 다운로드는 일반 앱 명령에서 수행하지 않습니다.

[객관식 평가·ARC 가져오기](docs/multiple-choice.md) · [누적 편집](docs/campaigns.md) · [외부 SAE](docs/sae-adapters.md) · [v0.3 검증](docs/validation-v0.3.md) · [릴리스 노트](docs/releases/v0.3.0.md)

고정된 공개 파일의 SHA-256을 확인한 재현 스크립트와 실제 측정 기록을 제공합니다. [ARC 표본과 SmolLM2 편집 캠페인](docs/arc-reference-validation.md), [GPT-2와 공개 SAE](docs/external-sae-reference-validation.md)에 성공·거부·부작용과 적용 범위를 함께 기록합니다. 전체 ARC 공식 점수나 정식 SAEBench 결과로 해석하지 않습니다.

## 기존 연구 흐름

왼쪽 **연구 프로토콜**에서 실행합니다. 긴 작업은 현재 모델 세션과 revision에 연결된 대기열에서 순서대로 실행하고 취소할 수 있습니다.

| 연구 질문 | 실행하는 기능 | 확인해야 할 범위 |
|---|---|---|
| 편집 후 실제 정답이 늘었나? | JSON/JSONL 분할 검증 → 원본/현재 greedy 정답률·F1·로그확률 비교 → paired bootstrap 구간 | 사용한 데이터와 채점 규칙에 대한 결과 |
| 평균 뒤에 부작용이 숨었나? | 예제별·그룹별 최악 변화, 전체 누적 overlay와 원본 비교 | 평가하지 않은 능력까지 보장하지 않음 |
| 어떤 내부 위치가 영향을 주나? | 정상 입력의 prompt-only 활성화를 대조 입력에 패칭 | 지정한 corruption·위치·점수에 대한 인과적 효과 |
| 특징 후보가 다른 입력에서도 나타나나? | discovery 라벨 관련성으로 후보 선정 → holdout 관련성·실제 제거 효과 | 의미는 검증할 가설로 표시 |
| 희소한 활성화 특징을 학습할 수 있나? | 실제 ReLU SAE 학습·SafeTensors 저장·분리 데이터의 재구성 및 행동 측정·feature 개입 | 작은 참조 SAE; 외부 변환은 별도의 명시적 standard/ReLU 계약 |
| 큰 텐서의 일부 방향을 검사할 수 있나? | 전체 gradient 없이 최대 4,096개 좌표의 방향 미분·곡률·실측 | 모델 전체 실행 메모리는 여전히 필요 |
| 손상이 큰 제안을 거부할 수 있나? | dtype-aware trust radius·backtracking·예제별 보존 한도·한 번의 독립 검사 | 기준을 통과한 제안만 적용; 유한 표본의 경험적 조건 |
| 작은 회로에서 정확한 명제를 증명할 수 있나? | 내장 데모의 고정 활성화·마지막 선형층에 대한 유리수 구간 경계 | 정확한 실수 affine 회로에 한정; 전체 floating-point 모델 증명 아님 |

[변경 내역](CHANGELOG.md) · [평가 프로토콜](docs/evaluation.md) · [해석 실험](docs/interpretability.md) · [편집·경계 수식](docs/editing.md) · [연구 근거](docs/research-notes.md) · [로드맵](docs/research-roadmap.md)

v0.2에서도 공개 사전 학습 모델 **SmolLM2-135M-Instruct**의 생성·편집 비교·방향별 분석·패칭·SAE 경로를 CPU로 실행했습니다. 당시 로그확률 개선이 정답률 개선으로 이어지지 않았고, 작은 SAE의 holdout 재구성도 부족했습니다. 고정 revision, 수치, 원본 복구 확인, 재현 코드는 [v0.2 실제 모델 검증 기록](docs/real-model-validation.md)에 보존했습니다.

## 빠르게 실행하기

Python 3.10 이상. 권장 Python 3.11 또는 3.12.

```bash
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research]"
nwl serve --demo
```

브라우저에서 **http://127.0.0.1:8765** 를 엽니다. 처음 실행하면 작은 문자 예측 모델을 로컬에서 학습합니다. 모델 다운로드 없이 가중치 편집과 실제 출력 변화 비교를 바로 사용할 수 있습니다.

Windows PowerShell에서는 활성화 스크립트를 실행하지 않고 다음처럼 사용할 수 있습니다.

```powershell
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\.venv\Scripts\nwl.exe serve --demo
```

CPU 전용 PyTorch를 설치하려면 research extra보다 먼저 아래 명령을 실행합니다. NVIDIA GPU를 사용할 때는 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 드라이버와 호환되는 CUDA 빌드를 선택하세요.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

가중치 탐색·수정·내보내기와 수치적 SVD만 필요하면 `python -m pip install -e .`로 설치할 수 있습니다. PyTorch가 없으면 추론·기울기 실험과 학습 데모는 비활성화됩니다.

## 실제 모델 열기

```bash
nwl serve --models-dir /path/to/local/models --workspace /path/to/nwl-work
```

Windows 예:

```powershell
.\.venv\Scripts\nwl.exe serve --models-dir "D:\Models" --workspace "D:\NWL"
```

모델 목록에서 체크포인트를 고르거나, 설정한 모델 디렉터리 기준 상대 경로를 입력합니다. 모델 디렉터리에는 기존에 다운로드한 파일을 넣습니다. 앱에서 Hugging Face 로그인·다운로드를 수행하지 않습니다.

| 파일/모델 | 탐색·편집 | 실행·분석 |
|---|---|---|
| 단일 `.safetensors` | 지원 | 완전한 체크포인트와 실행 설정·토크나이저가 있을 때 |
| SafeTensors sharded checkpoint + index | 지원 | 지원하는 로컬 Transformers causal LM일 때 |
| F16, BF16, F32, F64 | 조회·수정·내보내기 | 런타임 제약에 따름 |
| 정수·BOOL 텐서 | 조회 | 편집/미분 불가 |
| 비양자화 MLX SafeTensors | 표준 dtype이면 탐색·편집 | MLX 실행 엔진 미구현 |
| GGUF, packed 4/8-bit, Float8 | 미지원 | 미지원 |
| pickle `.bin` / `.pt` / 원격 모델 코드 | 로드하지 않음 | 로드하지 않음 |

사전 학습 모델 실행에는 `config.json`, 토크나이저 파일, 전체 SafeTensors 체크포인트가 필요합니다. **실행·분석에는 모델 하나의 전체 파일을 모은 체크포인트 폴더를 여는 방식을 권장합니다.** sharded 모델은 shard 하나가 아닌 체크포인트 폴더를 엽니다. 지원되지 않는 구조여도 표준 SafeTensors 가중치 탐색은 사용할 수 있습니다. 동일한 파라미터를 공유하는 여러 이름이 체크포인트에 별도로 저장되어 있으면, 해당 파라미터에 대한 개입 실험은 중복 저장을 해소한 체크포인트가 필요합니다.

## 화면에서 할 수 있는 일

1. **가중치 탐색** — 이름 검색, dtype/shape/크기 확인, 2차원 부분 보기와 히트맵. 높은 차원의 텐서는 앞쪽 축을 행으로 펼칩니다. 통계는 현재 보이는 창에 대한 값입니다.
2. **수치 편집** — 셀 값 직접 지정, 선택 영역에 더하기·배율 적용·0 설정. 실제 dtype으로 반올림된 값을 저장합니다. 변경 묶음별 Undo/Redo와 revision 충돌 검사를 지원합니다.
3. **민감도** — 프롬프트·목표 출력·가중치 위치·변화량을 지정합니다. `gradient × effective_delta` 예측과 실제 개입 후 점수 변화를 나란히 보여줍니다.
4. **평가** — JSON 예제 집합의 목표 토큰 로그확률을 측정합니다. 그룹은 사용자가 붙인 이름이며, 코딩·수학 능력을 자동으로 식별한 결과가 아닙니다.
5. **후보 탐색** — 선택한 텐서에서 평균 평가 점수에 대한 절대 기울기가 큰 좌표를 찾습니다. 후보를 선택해 실제 개입 실험으로 이어갈 수 있습니다.
6. **Ablation / 활성화** — 영역을 임시로 0으로 만든 결과를 비교하고 실제 forward hook으로 활성화 통계를 수집합니다. 실험 후 모델은 복구됩니다.
7. **수치적 SVD** — 작은 행렬의 singular value, 에너지 비율, 재구성 오차를 계산합니다. SVD는 의미적 기능 분해나 VPD 구현이 아닙니다.
8. **조건부 편집 제안** — 목표 예제의 기울기를 보존 예제의 점수 기울기 영공간으로 투영합니다. 제안 적용 전 목표/보존 예제를 실제로 재평가합니다. 같은 모델 세션과 revision에서만 한 번의 원자적 변경으로 적용합니다.
9. **패치와 체크포인트** — SHA-256으로 원본을 확인하는 sparse JSON patch, 변경 이력, 별도 경로로의 새 체크포인트 내보내기.
10. **실험 기록** — 입력, 결과, 시각, 세션, revision, 원본 지문, 정확한 가중치 변경 snapshot을 로컬에 저장합니다.

v0.1의 개입 실험은 호환성을 위해 유지합니다. 실제 적용 전 검사까지 연결하려면 **연구 프로토콜 → 검증한 편집**을 사용하세요. 기존 `optimize`의 측정 제안과 새 `guarded_optimize`의 조건 통과 제안은 서로 구분됩니다.

### 첫 실험

1. `--demo`로 실행하거나 화면의 데모 버튼을 누릅니다.
2. `head.weight`를 선택합니다.
3. 프롬프트 `hello`, 목표 문자열 ` world`를 입력합니다. **앞의 공백도 데이터입니다.**
4. 후보 탐색을 실행해 상위 좌표를 선택합니다.
5. 변화량 `0.01`로 민감도 분석을 실행합니다.
6. 예측과 실측의 차이를 보고 가중치를 적용합니다. Undo하면 원래 출력으로 돌아오는지 확인합니다.

데모는 함께 제공되는 짧은 합성 문장을 외우도록 학습한 **12,124개 파라미터의 문자 MLP**입니다. 데모 예제는 학습 데이터와 겹칩니다. 잘 맞힌다고 언어·코딩·산술 능력을 입증하는 것은 아닙니다. 실제 LLM 연구에서는 학습/편집에 쓰지 않은 평가셋과 별도 보존셋을 준비하세요.

### 파일로 독립 평가 실행

`examples/holdout-demo.jsonl`은 파일 형식과 실행을 확인하는 데모 데이터이며 사전 학습과 독립된 benchmark가 아닙니다. 실제 데이터는 각 행에 `id`, `prompt`, `target`, `split`을 넣고, 여러 정답은 `answers` 배열에 함께 넣습니다. 같은 정규화 프롬프트를 여러 행으로 반복하면 거부합니다.

```bash
nwl validate-dataset examples/holdout-demo.jsonl
nwl evaluate --model models/tiny-demo --dataset examples/holdout-demo.jsonl --split holdout --output evaluation.json
```

현재 편집을 CLI에서 평가하려면 `--patch weight-patch.json`을 추가합니다. 보고서는 데이터·실행 프로토콜·실제 점수·정확한 가중치 패치를 포함하며 기존 출력 파일을 덮어쓰지 않습니다. 정답률/F1은 0~1 범위이고 로그확률 변화와 구분합니다. bootstrap은 표본의 불확실성 추정이며 데이터 독립성이나 전역 보존의 증명이 아닙니다.

선택적으로 실제 EleutherAI `lm-evaluation-harness`에 연결할 수 있습니다.

```bash
python -m pip install -e ".[evaluation]"
```

Python의 `create_lm_eval_adapter(runtime)`는 현재 workspace의 가중치를 사용하는 실제 `lm_eval.api.model.LM` 구현체를 만듭니다. 지원 요청은 `loglikelihood`, `loglikelihood_rolling`, greedy `generate_until`입니다. adapter 이후 편집하면 새 adapter가 필요합니다. 외부 dataset 다운로드나 생성 코드 실행을 앱에서 자동 수행하지 않습니다. [정확한 설치·호출·검증 범위](docs/evaluation.md)를 확인하세요.

### 객관식 평가와 누적 편집 실행

```bash
nwl validate-choices examples/multiple-choice-demo.json
nwl evaluate-choices --model models/tiny-demo --dataset examples/multiple-choice-demo.json --normalization sum --output choices-report.json
nwl validate-campaign examples/edit-campaign-demo.json
nwl campaign --model models/tiny-demo --plan examples/edit-campaign-demo.json --output campaign-report.json
```

위 예제는 형식과 동작 확인용입니다. `campaign`은 원래 편집 상태를 보존하는 **제안 생성 명령**입니다. UI의 누적 편집 화면에서는 승인된 제안을 현재 revision에서 한 번의 변경으로 적용하고 Undo할 수 있습니다. 최종 감사에 사용한 데이터를 다시 사용하면 새로운 독립 감사가 되지 않습니다. UI의 재사용 표시는 같은 workspace에 남은 유한한 기록 범위입니다.

이미 받은 공식 ARC Parquet 파일을 변환하려면 `nwl prepare-arc /path/to/test-00000-of-00001.parquet --config ARC-Easy --source-split test --limit 64 --seed 1729 --output arc64.json`을 사용합니다. Parquet에는 `pyarrow`가 필요합니다. 외부 SAE는 UI의 **외부 SAE** 화면이나 `nwl import-sae --help`를 사용합니다. 앱에서 가져오는 소스 경로는 설정한 모델 디렉터리 안에 있어야 합니다.

## 평가 점수를 읽는 법

기존 개입 실험과 편집 목적 함수의 점수는 **목표 문자열의 토큰별 로그확률을 평균한 값**입니다. 0에 가까울수록 그 문자열에 높은 확률을 부여합니다. 여러 예제의 점수는 예제별 평균을 다시 평균합니다. v0.2 독립 평가는 여기에 자유 생성의 정답률·F1을 별도 지표로 추가합니다.

- `actual_change`는 특정 예제에서 측정한 변화입니다. 정확도 `%p`가 아닙니다.
- `predicted_change`는 현재 지점의 1차 근사입니다. 큰 변경에는 오차가 커질 수 있습니다.
- `effective_delta`는 파일 dtype의 반올림을 반영합니다. BF16에서는 요청한 작은 변경이 0이 될 수 있습니다.
- 보존 예제 점수가 유지돼도 모든 출력이나 다른 능력이 보존됐다는 보장은 없습니다.
- 기존 개입의 prompt/target은 분리하여 토큰화합니다. 새 객관식 평가는 연결한 문자열의 토큰 경계와 조건부 로그확률 합을 검사합니다. 두 점수는 다른 프로토콜입니다. 서로 다른 토크나이저/모델 간 절대 점수를 일반 성능 지표로 비교하지 마세요.

수식·측정 범위·재현 방법은 [분석 설계](docs/architecture.md), 9가지 목표별 구현 경계는 [연구 로드맵](docs/research-roadmap.md)에 정리했습니다.

## 메모리와 기본 제한

파일 탐색은 mmap과 부분 읽기를 사용합니다. 추론·역전파는 모델을 메모리에 올려야 합니다. **참조 런타임은 기본적으로 float32로 실행하고, 체크포인트에 F64 텐서가 하나라도 있으면 모델 전체를 float64로 실행합니다.** F16/BF16 저장값은 float32로 읽고, 편집·개입 값은 원래 파일 dtype으로 반올림합니다. 따라서 일반 배포 엔진의 F16/BF16 실행과 수치 결과가 완전히 같다고 보장하지 않습니다. GPU 유무와 관계없이 모델 크기·연산 dtype·컨텍스트에 따라 메모리 사용량이 달라집니다.

| 항목 | v0.3 기본값 |
|---|---:|
| 실행 체크포인트의 저장 원소 수 · buffer 포함 | 100,000,000 |
| 선택 텐서 기울기 분석 | 4,194,304 원소 |
| SVD 행렬 | 262,144 원소 |
| 연구용 시퀀스 | 최대 512토큰, 모델 컨텍스트 이내 |
| 한 번에 보거나 변경하는 창 | 65,536셀 |
| sparse overlay / Undo 저장 셀 수 | 각각 최대 250,000 |
| Undo 이력의 변경 묶음 수 | 최대 1,000 |
| 단일 텐서 전체를 배열로 읽는 상한 | 100,000,000 원소 |
| 한 번의 조건부 편집 제안 | 최대 4,096좌표 |
| 한 번의 생성 | 최대 128토큰, 입력과 합쳐 연구용 시퀀스 제한 이내 |
| 데이터셋 / 한 분할 평가 | 최대 1,024 / 256예제 |
| Paired bootstrap | 최대 5,000회 |
| SAE 학습/평가 | 각 64예제, 256특징, 1,000스텝, 모듈 폭 4,096 이내 |
| 외부 SAE 변환 | 최대 65,536특징, encoder 32,000,000좌표, 파일 256 MiB |
| 객관식 선택지 | 문항당 2–8개, 데이터 2 MiB |
| 누적 편집 계획 | 최대 8단계, 전체 요청 좌표 16,384개, 계획 256 KiB |
| 연구 작업 대기열 / 보관 상태 | 실행 중 포함 최대 8개 / 최근 64개 |

실행 모델 제한은 `NWL_MAX_RUNTIME_PARAMETERS`로 조절할 수 있습니다. 이 값을 늘려도 다른 텐서/시퀀스 제한은 자동으로 늘어나지 않습니다. Undo 저장 셀 수는 같은 셀을 여러 번 수정한 기록도 각각 계산합니다. 이력 한도에 도달하면 새 체크포인트로 내보내고 다시 열어 계속 작업합니다. GPU 성능 수치는 이 저장소에서 측정하지 않았습니다.

```bash
NWL_DEVICE=cuda NWL_MAX_RUNTIME_PARAMETERS=500000000 nwl serve --models-dir ./models
```

PowerShell:

```powershell
$env:NWL_DEVICE = "cuda"
$env:NWL_MAX_RUNTIME_PARAMETERS = "500000000"
.\.venv\Scripts\nwl.exe serve --models-dir "D:\Models"
```

`NWL_DEVICE`는 `auto`(CUDA 사용 가능 시 CUDA, 아니면 CPU), `cpu`, `cuda`, `cuda:N`, `mps`를 지원합니다. 처음에는 작은 체크포인트로 실제 메모리 사용량을 확인하세요.

`NWL_MEMORY_BUDGET_MB`를 설정하면 알려진 파라미터·분석 버퍼 계획값에 대해 사전 검사를 합니다. 이 추정에는 모든 활성화, allocator, 로딩 중간값이 포함되지 않으므로 peak RAM/VRAM 상한은 아닙니다. 자원 계산과 GPU 검증 범위는 [편집 문서](docs/editing.md)에 명시했습니다.

## 저장과 재현

```text
.nwl/
  exports/       새로 내보낸 체크포인트
  experiments/   실험 입력·결과·revision·지문
  snapshots/     해당 실험의 검증 가능한 가중치 패치
  sae/           모델·레이어·revision에 연결된 SAE 가중치와 manifest
```

- 원본 가중치는 열기·편집·실험 중에 수정하지 않습니다.
- 편집 overlay와 Undo 이력은 메모리에 있습니다. **종료하거나 다른 모델을 열기 전에 패치 또는 새 체크포인트를 저장하세요.**
- 실험 기록과 weight snapshot은 디스크에 남습니다. UI의 실험 JSON에는 snapshot 식별자가 포함됩니다. `/api/snapshots/{weight_snapshot_sha256}`에서 해당 패치를 받을 수 있습니다.
- 원본 파일이 외부에서 변경되면 계속 쓰지 않고 다시 열도록 요구합니다.
- 일반 조회는 파일 stat 변경을 확인합니다. Windows에서는 `ctime`이 생성 시각일 수 있어, 이미 원본 지문을 계산한 세션의 패치 생성·검증과 체크포인트 내보내기에서 파일 내용을 다시 해시합니다. 대형 모델은 이 단계에 추가 읽기 시간이 필요합니다. 원본을 다른 프로그램에서 동시에 수정하지 마세요.
- 새 체크포인트 내보내기는 원본과 다른 경로에만 허용하며 기존 대상을 덮어쓰지 않습니다.
- 폴더로 내보내면 지원 목록에 있는 config/tokenizer 파일을 함께 복사합니다. `.safetensors` 파일 하나로 내보내면 가중치만 저장하며, sharded 체크포인트는 폴더로 내보내야 합니다.
- 작업 중 생성한 모델·실험 파일과 자격 증명은 Git에 포함하지 않습니다. 문서에는 재현 가능한 합성 예제와 선택한 공개 모델의 검증 결과를 담았습니다.
- 연구 작업 상태는 서버 세션에만 남습니다. 성공한 실험 기록·패치·SAE artifact는 디스크에 남습니다. 취소는 현재 연산이 끝난 뒤 임시 개입을 복구하고 완료됩니다.

## 개발 및 검증

```bash
python -m pip install -e ".[research,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
python -m build
```

테스트는 실제 SafeTensors 파일, 오프라인 데모, 로컬에서 생성한 GPT-2 체크포인트를 사용합니다. 기울기를 central finite difference와 비교하고, 예외 시 임시 개입 복구, BF16 반올림, sharded export, 원본 무변경, 경로 이탈, 오래된 revision 등을 검증합니다. GPT-2 fixture는 런타임 연결을 검증하기 위한 작은 모델이며 품질 벤치마크가 아닙니다.

API 문서는 실행 후 http://127.0.0.1:8765/docs 에서 볼 수 있습니다. API 쓰기 요청은 `/api/state`가 반환한 토큰을 `X-NWL-Token` 헤더로 보내야 합니다. [API 사용 예](examples/api_session.py)는 표준 라이브러리만 사용합니다.

현재의 실제 테스트 결과와 확인하지 못한 환경은 [v0.3 검증 기록](docs/validation-v0.3.md)에 정리했습니다. [v0.2 기록](docs/validation.md)과 UI 통합 검사의 [별도 실행법](tests/ui/README.md)도 제공합니다.

## 운영 경계

서버는 기본 명령에서 `127.0.0.1`에만 바인딩합니다. 사용자 계정·원격 사용자 인증·다중 사용자 격리는 구현하지 않았습니다. 인터넷에 직접 노출하지 않는 로컬 연구 앱입니다. 모델 실행 코드는 `trust_remote_code=False`, `local_files_only=True`를 사용합니다.

## 프로젝트 구조

| 파일 | 역할 |
|---|---|
| `neural_weight_lab/tensors.py` | 형식 검증, mmap, overlay, patch, Undo/Redo, export |
| `neural_weight_lab/runtime.py` | 모델 실행, autograd, 개입, SVD, 조건부 제안 |
| `neural_weight_lab/evaluation.py`, `lm_eval_adapter.py` | 분할·지표·원본 비교·harness 연결 |
| `neural_weight_lab/multiple_choice.py`, `benchmarks.py` | 조건부 선택지 평가·고정 ARC 변환 |
| `neural_weight_lab/campaigns.py` | 고정 순차 편집·보존·기억 유지 행렬·최종 감사 |
| `neural_weight_lab/interpretability.py` | 패칭·대조 프로파일·SAE |
| `neural_weight_lab/sae_adapters.py`, `cli_research.py` | 명시적 외부 SAE 변환·파일 연구 명령 |
| `neural_weight_lab/certificates.py` | 고정 affine 회로의 정확한 유리수 경계 |
| `neural_weight_lab/jobs.py`, `research_api.py` | 취소 가능한 직렬 작업·검증된 연구 API |
| `neural_weight_lab/app.py` | API, 직렬화된 모델 상태, 실험 journal |
| `neural_weight_lab/static/` | 빌드 없는 로컬 UI |
| `tests/` | 저장·수치·런타임·HTTP 검증 |
| `docs/` | 구현 범위, 수식, 다음 연구 단계 |

Public research repository. All rights reserved; dependency licenses remain separate.
