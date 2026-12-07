# 독립 평가와 변경 전후 비교

v0.2는 목표 토큰 로그확률에 더해 **실제로 생성한 답의 일치율**을 측정합니다. 동일한 데이터·생성 길이·중단 문자열로 원본 체크포인트와 현재 편집 상태를 각각 실행하고, 예제별·그룹별 변화와 관측된 최악 변화를 반환합니다. 결과가 좋아졌다는 주장에는 어떤 데이터와 지표에서 좋아졌는지가 함께 따라야 합니다.

## 데이터 형식과 분할

JSON 배열, `{"name": "평가 이름", "examples": [...]}` 객체, JSONL을 지원합니다. 파일의 각 예제는 다음 형태입니다.

```json
{"id":"holdout-001","prompt":"The label is green. Label:","target":" green","answers":[" green","green"],"group":"extraction","split":"holdout"}
```

| 필드 | 의미 |
|---|---|
| `id` | 중복되지 않는 예제 식별자. 생략하면 행 순서에 따른 식별자 생성 |
| `prompt` | 모델에 주는 실제 입력 |
| `target` | 로그확률을 계산할 목표 문자열. 공백도 포함 |
| `answers` | 생성 답을 비교할 정답들. 생략하면 `[target]`; `target`을 반드시 포함 |
| `group` | 사용자가 정한 평가 그룹. 자동으로 식별한 능력이 아님 |
| `split` | `edit`, `validation`, `holdout` 중 하나. 반드시 명시 |

`edit`은 변경 방향을 찾는 데, `validation`은 변경량·알고리즘을 선택하는 데 사용할 수 있습니다. `holdout`은 선택을 끝낸 뒤 한 번 평가하는 용도입니다. holdout 결과를 보고 다시 조정했다면 그 데이터는 이후 독립 평가셋으로 취급하면 안 됩니다. 프로그램이 데이터 이름만으로 연구자의 이전 사용 이력을 알아낼 수는 없습니다.

로더는 다음 충돌을 거부합니다.

- 동일한 `id`
- 같은 분할 안에서도 중복된 정규화 `prompt` + `target`
- 같은 정규화 `prompt`의 반복 — 분할이나 정답이 달라도 거부. 대체 정답은 한 예제의 `answers`로 묶어 같은 질문을 독립 표본처럼 중복 계산하지 않음
- 모호한 중복 JSON 키, 알려지지 않은 필드, 비유한 값, 누락된 분할

중복 검사의 정규화는 Unicode NFKC, 대소문자 접기, 연속 공백 축약입니다. 문장부호는 유지합니다. 이는 **제공된 파일 안의 탐지 가능한 중복 검사**입니다. 패러프레이즈, 서로 다른 파일 사이의 중복, 공개되지 않은 사전 학습 데이터까지 검사하지는 않습니다. 정규화 정책과 데이터 SHA-256은 결과에 기록됩니다.

### 함께 제공하는 예제

- [`holdout-demo.jsonl`](../examples/holdout-demo.jsonl): 앱 조작과 비교 기능을 확인하는 작은 데모. 학습용 합성 코퍼스와 겹치므로 일반화 성능 검증에 사용할 수 없습니다. 앱은 알려진 학습 코퍼스와 문자 그대로 겹치는 예제 ID를 별도로 표시합니다.
- [`holdout-format.jsonl`](../examples/holdout-format.jsonl): 외부 모델에 쓸 파일 형식을 보여주는 합성 예제. 정식 벤치마크나 데이터 오염이 없다고 확인된 평가셋은 아닙니다.

파일은 2 MiB, 전체 예제는 1,024개, 한 번 실행하는 분할은 256개로 제한합니다. 원시 UTF-8 입력과 기본값을 채운 정규화 payload에 각각 2 MiB 제한을 적용합니다. 자동으로 생성하는 hash·분할 개수·중복 검사 metadata는 정규화 payload 크기에서 제외하므로 반환된 객체를 다시 검증해도 결과가 같습니다. 그 객체를 문자열로 저장해 다시 읽을 때에는 원시 입력 크기 제한이 다시 적용됩니다. 대형 벤치마크는 명시적인 샤드로 나누되 결과를 합치는 통계 단위를 따로 관리해야 합니다. 작은 파일에 임의로 `holdout` 이름을 붙였다고 평가 품질이 높아지지는 않습니다.

## 지표와 생성 규칙

| 지표 | 계산 |
|---|---|
| `exact_match` | 생성 문자열이 정답 문자열 중 하나와 정확히 같으면 1, 아니면 0 |
| `normalized_exact_match` | NFKC·대소문자 접기·공백 축약 후 일치 여부 |
| `token_f1` | 정규화한 문자열을 공백으로 나눈 토큰의 중복 횟수를 보존한 F1; 여러 정답 중 최댓값 |
| `mean_target_logprob` | 지정한 `target`의 토큰별 로그확률 평균 |

세 가지 답 지표는 0–1 범위입니다. 0.1 차이를 백분율로 표시하면 10%p입니다. 로그확률 차이에는 이런 변환을 적용하면 안 됩니다. 모든 평균은 **예제별 지표의 산술평균**이며 긴 답에 더 큰 가중치를 주지 않습니다.

정답 비교·토큰 겹침은 [SQuAD 평가 코드](https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py)에도 사용되는 일반적인 평가 방식입니다. 이 구현은 다국어 입력을 고려해 영문 관사나 문장부호를 삭제하지 않습니다. 따라서 **공식 SQuAD 점수와 동일한 지표라는 주장을 하지 않습니다.** 공백 기반 F1은 한국어 형태소 분석이나 모델 토큰 기반 F1도 아닙니다.

생성은 greedy이며 기본 길이는 최대 32토큰, 기본 중단 문자열은 줄바꿈입니다. 중단 문자열은 반환 답에서 제거하고 EOS 또는 길이 제한으로 끝났는지도 기록합니다. 정답 길이에 맞춰 출력을 잘라 정답률을 높이지 않습니다. 모델 한계를 넘는 예제는 조용히 자르지 않고 거부합니다. 생성 길이·중단 문자열·정규화·라이브러리 버전이 달라지면 서로 다른 프로토콜입니다. Greedy는 샘플링하지 않는다는 뜻이며 다른 장치·라이브러리 버전에서 비트 단위 재현성을 보장하는 뜻은 아닙니다.

보고서의 `versions`에는 Python·NumPy·PyTorch 버전을 기록합니다. Hugging Face backend에서만 설치된 Transformers·Tokenizers 배포 버전도 기록하며, 해당 배포 metadata를 찾을 수 없으면 `null`로 표시합니다. 데모 backend는 이 두 선택적 패키지의 버전을 조회하지 않습니다.

## 기준 모델 복원과 실패 처리

비교는 현재 열어 둔 체크포인트의 **파일에 저장된 원본**과 **현재 누적 편집 전체** 사이에서 수행됩니다. 마지막 편집 하나만을 비교하는 기능으로 해석하면 안 됩니다.

원본 측정 동안에는 실행 모델에서 sparse patch에 해당하는 좌표만 원래 값으로 돌립니다. 모든 복구값을 수정 전에 저장하고, 공유 저장소를 가리키는 alias들의 원본 값이 일치하는지 검사합니다. float buffer도 같은 방식으로 처리합니다. 성공·예외·작업 취소 모두 `finally`에서 실행 모델을 현재 편집 상태로 복구합니다. 원본 파일, 편집 overlay, revision, Undo 이력은 바뀌지 않습니다.

결과에는 원본 fingerprint, 현재 patch SHA-256, 데이터 SHA-256, revision, 런타임 설정이 들어갑니다. 웹 앱의 실험 journal은 실제 가중치 패치도 snapshot으로 저장합니다. 파이썬 API를 직접 쓸 때는 호출자가 동일 모델에 대한 동시 작업을 직렬화해야 합니다.

실행 시간·생성 토큰 수·목표 토큰 수·forward 호출 수를 따로 기록합니다. `model_storage_bytes`는 로드된 텐서의 실제 저장소 크기이며 전체 RAM/VRAM 최고 사용량은 아닙니다. 활성화·allocator 예약·다른 프로세스 비용은 포함하지 않습니다.

## 불확실성의 범위

변경 전후를 같은 예제로 묶어 차이를 계산하고, 그 **쌍을 함께 복원 추출**해 평균 차이의 95% percentile interval을 계산합니다. seed는 이 bootstrap에만 사용됩니다. [Koehn(2004)](https://aclanthology.org/W04-3250/)의 paired bootstrap 방법을 단순한 예제별 지표 평균에 적용한 것입니다.

한 예제뿐인 그룹에는 구간을 만들지 않고 `insufficient_examples`를 반환합니다. 20개 미만의 작은 표본, 모든 차이가 같은 퇴화 구간에는 별도 설명을 붙입니다. 같은 대화·문서에서 파생된 예제처럼 서로 강하게 연관된 표본에서는 독립 예제 재표집이 불확실성을 과소평가할 수 있습니다. 이 버전은 군집 bootstrap, 다중비교 보정, 공식적인 전역 보존 검정을 구현하지 않습니다. 95% 구간은 보지 않은 모든 입력의 안전성이나 지능 향상 보증이 아닙니다.

전체 평균 외에 그룹별 평균, 예제별 결과, 지표별 최악 변화, 개선/악화된 예제 수를 제공합니다. 평균이 상승해도 특정 예제가 악화되는 현상을 숨기지 않습니다.

## 파이썬 API

```python
from pathlib import Path
from neural_weight_lab.evaluation import parse_dataset, compare_evaluation
from neural_weight_lab.runtime import ResearchRuntime, create_demo
from neural_weight_lab.tensors import TensorWorkspace

data = parse_dataset(Path("examples/holdout-demo.jsonl").read_text(encoding="utf-8"))
model_dir = create_demo(Path("models/tiny-demo"))
with TensorWorkspace(model_dir) as weights:
    runtime = ResearchRuntime(weights)
    # weights.edit(...)로 변경한 뒤 호출하면 원본과 현재 누적 편집을 비교합니다.
    report = compare_evaluation(
        runtime, data, split="holdout", max_new_tokens=32,
        stop=["\n"], bootstrap_samples=1000, seed=1729,
    )
    print(report["difference"]["aggregate"])
```

`evaluate_dataset(...)`는 현재 상태만 평가합니다. 둘 다 `check_cancel` 콜백을 받아 각 예제와 생성 토큰 사이에서 호출합니다. 콜백이 예외를 발생시키면 작업을 중단하고 원본 측정 중이던 임시 변경을 복구합니다.

## lm-evaluation-harness 연결

[공식 Model Guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md)와 [LM 인터페이스](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/model.py)에 따라 실제 `lm_eval.api.model.LM` 하위 클래스를 생성하는 선택적 adapter를 제공합니다.

```bash
python -m pip install -e ".[research,evaluation]"
```

```python
from lm_eval.api.instance import Instance
from neural_weight_lab.lm_eval_adapter import create_lm_eval_adapter

adapter = create_lm_eval_adapter(runtime)
request = Instance(
    request_type="loglikelihood", doc={},
    arguments=("hello", " world"), idx=0,
)
log_probability_sum, is_greedy = adapter.loglikelihood([request])[0]
```

`runtime`은 열린 `TensorWorkspace`에 연결한 기존 `ResearchRuntime`입니다. 이 adapter를 harness의 Python 평가 API에 `lm`으로 전달할 수 있습니다. 작업 데이터·전처리·채점 코드는 호출자가 선택하고, 그 출처와 버전도 별도로 고정해야 합니다. adapter 생성 자체는 모델이나 데이터셋을 다운로드하지 않습니다.

지원하는 요청은 `loglikelihood`, `loglikelihood_rolling`, greedy `generate_until`입니다. 일반 앱 점수와 달리 harness loglikelihood는 토큰 로그확률의 **합**을 반환합니다. 문서 전체의 rolling likelihood는 토큰을 한 번씩 채점하며 마지막 불완전한 창에 앞선 문맥을 채웁니다. 문서당 16,384토큰, 호출당 256요청으로 제한합니다. 일반 loglikelihood는 긴 요청을 암묵적으로 잘라내지 않습니다.

인과적 모델의 context/continuation을 결합해 토큰화하며 prompt 끝의 공백은 continuation으로 이동합니다. 경계를 넘는 토큰 병합으로 prefix가 달라지는 경우에는 경계를 고쳐 입력하도록 거부합니다. 이 방식을 앱의 별도 prompt/target 토큰화와 동일한 점수라고 해석하지 마세요. 채팅 템플릿과 확률적 sampling, 지원하지 않는 생성 옵션은 조용히 무시하지 않습니다.

adapter는 만들 때의 revision과 patch 식별자에 묶입니다. 편집 후에는 새 adapter를 만들어야 합니다. 서로 다른 가중치를 같은 harness cache에 섞지 않도록 모델 버전·patch별로 cache 경로도 구분하세요.

검증 환경에서는 `lm-eval 0.4.13`, `datasets 3.6.0`, `transformers 4.57.6`, `huggingface-hub 0.36.2` 조합으로 실제 `LM` 생성과 로컬 메모리 데이터셋의 `evaluator.evaluate(...)` 실행까지 확인했습니다. 선택적 dependency는 Transformers 4.x와 호환되는 datasets/hub 범위를 함께 제한합니다. 온라인 벤치마크를 다운로드해 실행한 검증은 아닙니다.

## 아직 포함하지 않는 평가

코딩 정답률을 위한 생성 코드 실행 sandbox와 정식 외부 벤치마크 전체 실행은 별도 작업입니다. 이 버전은 생성된 코드를 호스트에서 실행하지 않으며, 예제 파일의 점수를 HumanEval·MMLU·GSM8K 결과처럼 표시하지 않습니다. 독립 데이터로 측정하기 전에는 알려지지 않은 능력 향상을 주장하지 않습니다.
