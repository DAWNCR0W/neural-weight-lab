# Neural Weight Lab

**가중치를 읽고 수정한 뒤, 그 효과를 실제 모델에서 측정하는 로컬 연구 도구.**

SafeTensors 편집기, 미분 기반 민감도 분석, 임시 개입 실험, 조건부 편집 제안과 실험 기록을 한 화면에 연결했습니다. Python 서버와 정적 웹 UI로 구성되어 별도 프런트엔드 빌드나 클라우드 계정이 필요하지 않습니다.

> **v0.1의 범위**: 실행 가능한 연구 워크벤치입니다. 모든 가중치의 의미를 해독하거나, 모든 입력에서 편집 결과와 다른 능력의 보존을 보장하는 제품은 아닙니다. 화면의 분석값은 실제 계산 결과이며, 검증하지 않은 의미 라벨·성능 향상률은 만들지 않습니다.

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

### 첫 실험

1. `--demo`로 실행하거나 화면의 데모 버튼을 누릅니다.
2. `head.weight`를 선택합니다.
3. 프롬프트 `hello`, 목표 문자열 ` world`를 입력합니다. **앞의 공백도 데이터입니다.**
4. 후보 탐색을 실행해 상위 좌표를 선택합니다.
5. 변화량 `0.01`로 민감도 분석을 실행합니다.
6. 예측과 실측의 차이를 보고 가중치를 적용합니다. Undo하면 원래 출력으로 돌아오는지 확인합니다.

데모는 함께 제공되는 짧은 합성 문장을 외우도록 학습한 **12,124개 파라미터의 문자 MLP**입니다. 데모 예제는 학습 데이터와 겹칩니다. 잘 맞힌다고 언어·코딩·산술 능력을 입증하는 것은 아닙니다. 실제 LLM 연구에서는 학습/편집에 쓰지 않은 평가셋과 별도 보존셋을 준비하세요.

## 평가 점수를 읽는 법

점수는 **목표 문자열의 토큰별 로그확률을 평균한 값**입니다. 0에 가까울수록 그 문자열에 높은 확률을 부여합니다. 여러 예제의 점수는 예제별 평균을 다시 평균합니다.

- `actual_change`는 특정 예제에서 측정한 변화입니다. 정확도 `%p`가 아닙니다.
- `predicted_change`는 현재 지점의 1차 근사입니다. 큰 변경에는 오차가 커질 수 있습니다.
- `effective_delta`는 파일 dtype의 반올림을 반영합니다. BF16에서는 요청한 작은 변경이 0이 될 수 있습니다.
- 보존 예제 점수가 유지돼도 모든 출력이나 다른 능력이 보존됐다는 보장은 없습니다.
- prompt와 target은 분리하여 토큰화합니다. 서로 다른 토크나이저/모델 간 절대 점수를 일반 성능 지표로 비교하지 마세요.

수식·측정 범위·재현 방법은 [분석 설계](docs/architecture.md), 9가지 목표별 구현 경계는 [연구 로드맵](docs/research-roadmap.md)에 정리했습니다.

## 메모리와 기본 제한

파일 탐색은 mmap과 부분 읽기를 사용합니다. 추론·역전파는 모델을 메모리에 올려야 합니다. **참조 런타임은 기본적으로 float32로 실행하고, 체크포인트에 F64 텐서가 하나라도 있으면 모델 전체를 float64로 실행합니다.** F16/BF16 저장값은 float32로 읽고, 편집·개입 값은 원래 파일 dtype으로 반올림합니다. 따라서 일반 배포 엔진의 F16/BF16 실행과 수치 결과가 완전히 같다고 보장하지 않습니다. GPU 유무와 관계없이 모델 크기·연산 dtype·컨텍스트에 따라 메모리 사용량이 달라집니다.

| 항목 | v0.1 기본값 |
|---|---:|
| 실행 모델의 체크포인트 파라미터 수 | 100,000,000 |
| 선택 텐서 기울기 분석 | 4,194,304 원소 |
| SVD 행렬 | 262,144 원소 |
| 연구용 시퀀스 | 최대 512토큰, 모델 컨텍스트 이내 |
| 한 번에 보거나 변경하는 창 | 65,536셀 |
| sparse overlay / Undo 저장 셀 수 | 각각 최대 250,000 |
| Undo 이력의 변경 묶음 수 | 최대 1,000 |
| 단일 텐서 전체를 배열로 읽는 상한 | 100,000,000 원소 |
| 한 번의 조건부 편집 제안 | 최대 4,096좌표 |
| 한 번의 생성 | 최대 128토큰, 입력과 합쳐 연구용 시퀀스 제한 이내 |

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

## 저장과 재현

```text
.nwl/
  exports/       새로 내보낸 체크포인트
  experiments/   실험 입력·결과·revision·지문
  snapshots/     해당 실험의 검증 가능한 가중치 패치
```

- 원본 가중치는 열기·편집·실험 중에 수정하지 않습니다.
- 편집 overlay와 Undo 이력은 메모리에 있습니다. **종료하거나 다른 모델을 열기 전에 패치 또는 새 체크포인트를 저장하세요.**
- 실험 기록과 weight snapshot은 디스크에 남습니다. UI의 실험 JSON에는 snapshot 식별자가 포함됩니다. `/api/snapshots/{weight_snapshot_sha256}`에서 해당 패치를 받을 수 있습니다.
- 원본 파일이 외부에서 변경되면 계속 쓰지 않고 다시 열도록 요구합니다.
- 일반 조회는 파일 stat 변경을 확인합니다. Windows에서는 `ctime`이 생성 시각일 수 있어, 이미 원본 지문을 계산한 세션의 패치 생성·검증과 체크포인트 내보내기에서 파일 내용을 다시 해시합니다. 대형 모델은 이 단계에 추가 읽기 시간이 필요합니다. 원본을 다른 프로그램에서 동시에 수정하지 마세요.
- 새 체크포인트 내보내기는 원본과 다른 경로에만 허용하며 기존 대상을 덮어쓰지 않습니다.
- 폴더로 내보내면 지원 목록에 있는 config/tokenizer 파일을 함께 복사합니다. `.safetensors` 파일 하나로 내보내면 가중치만 저장하며, sharded 체크포인트는 폴더로 내보내야 합니다.
- 모델 파일, 실험 프롬프트, 생성 결과, 토큰은 Git에 포함하지 않습니다.

## 개발 및 검증

```bash
python -m pip install -e ".[research,dev]"
ruff check .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest
python -m pip wheel . --no-deps --wheel-dir dist
```

테스트는 실제 SafeTensors 파일, 오프라인 데모, 로컬에서 생성한 GPT-2 체크포인트를 사용합니다. 기울기를 central finite difference와 비교하고, 예외 시 임시 개입 복구, BF16 반올림, sharded export, 원본 무변경, 경로 이탈, 오래된 revision 등을 검증합니다. GPT-2 fixture는 런타임 연결을 검증하기 위한 작은 모델이며 품질 벤치마크가 아닙니다.

API 문서는 실행 후 http://127.0.0.1:8765/docs 에서 볼 수 있습니다. API 쓰기 요청은 `/api/state`가 반환한 토큰을 `X-NWL-Token` 헤더로 보내야 합니다. [API 사용 예](examples/api_session.py)는 표준 라이브러리만 사용합니다.

초기 버전의 실제 테스트 결과와 확인하지 못한 환경은 [검증 기록](docs/validation.md)에 정리했습니다. UI 통합 검사는 [별도 실행법](tests/ui/README.md)을 참고하세요.

## 운영 경계

서버는 기본 명령에서 `127.0.0.1`에만 바인딩합니다. 사용자 계정·원격 사용자 인증·다중 사용자 격리는 구현하지 않았습니다. 인터넷에 직접 노출하지 않는 로컬 연구 앱입니다. 모델 실행 코드는 `trust_remote_code=False`, `local_files_only=True`를 사용합니다.

## 프로젝트 구조

| 파일 | 역할 |
|---|---|
| `neural_weight_lab/tensors.py` | 형식 검증, mmap, overlay, patch, Undo/Redo, export |
| `neural_weight_lab/runtime.py` | 모델 실행, autograd, 개입, SVD, 조건부 제안 |
| `neural_weight_lab/app.py` | API, 직렬화된 모델 상태, 실험 journal |
| `neural_weight_lab/static/` | 빌드 없는 로컬 UI |
| `tests/` | 저장·수치·런타임·HTTP 검증 |
| `docs/` | 구현 범위, 수식, 다음 연구 단계 |

Private research project. All rights reserved; dependency licenses remain separate.
