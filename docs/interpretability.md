# 입력별 기능 프로파일과 SAE 실험

이 모듈은 특정 입력에서 내부 활성화를 바꿔 **어떤 출력 점수가 얼마나 달라졌는지** 측정합니다. 모델 가중치 자체를 수정하는 실험과 구분하여, 내부 활성화에 임시 개입합니다. 결과에는 체크포인트 revision, 대상 모듈, 토큰 위치, 실제 점수와 해석 범위를 함께 남깁니다.

## 연구 근거와 구현 선택

| 원문 | 구현에 반영한 점 | 이번 구현에 포함하지 않은 점 |
|---|---|---|
| Zhang & Nanda, [Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042), ICLR 2024 | 입력의 corruption과 채점 방식에 따라 패칭 결과가 달라질 수 있으므로 원문 입력·위치 매핑·채점 기준을 명시 | 논문의 모든 corruption 기법·logit-difference 실험 재현, 모델 전체 회로 발견 |
| Templeton et al., [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), 2024 | ReLU 사전 학습, 재구성·희소도·실제 개입 결과를 분리 | Claude SAE·원문 데이터·대규모 학습·자동 의미 검증 |
| Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093), 2024 | 재구성만으로 평가를 끝내지 않고 feature 활성 비율·죽은 feature·출력 변화를 보고 | Top-K SAE, 원문 학습 규모와 성능 재현 |
| Karvonen et al., [SAEBench](https://proceedings.mlr.press/v267/karvonen25a.html), ICML 2025 | 재구성·희소도 같은 대리 지표의 개선과 실제 유용성을 구분 | SAEBench 전체 평가 세트나 공식 점수 산출 |

원문의 결과는 이 프로그램의 실험 결과가 아닙니다. 아래 알고리즘은 이 저장소에서 구현한 작은 참조 실험이며, 특정 모델에서 의미 있는 특징이 발견되는지는 별도 데이터와 실험으로 확인해야 합니다.

## 1. Activation patching

`activation_patch`는 다음 세 점수를 실제 모델에서 계산합니다.

1. `clean_score`: clean prompt에 대한 목표 출력의 평균 토큰 로그확률.
2. `corrupt_score`: corrupted prompt에 대한 같은 목표 출력의 점수.
3. `patched_score`: corrupted prompt 실행 중 선택한 모듈의 활성화를 clean prompt의 활성화로 바꾼 점수.

clean 활성화는 **목표 문자열을 넣지 않은 prompt-only 실행**에서 얻습니다. 목적지 또한 prompt의 토큰 위치만 지정할 수 있습니다. 목표 토큰의 활성화를 가져오거나 교체하는 방식으로 정답이 유입되지 않도록 제한합니다.

```python
from neural_weight_lab.interpretability import activation_patch

result = activation_patch(
    runtime,
    clean_prompt="hello ",
    corrupted_prompt="the s ",
    target="w",
    module="head",
    clean_positions=[5],
    corrupt_positions=[5],
    features=None,  # 선택 위치의 전체 feature를 교체
)
```

위 예시는 내장 문자 모델용입니다. Transformers 모델에서는 실제 `named_modules()` 이름, 예를 들어 작은 GPT-2의 `transformer.h.0` 등을 선택합니다. 단순히 이름이 같다는 이유로 다른 모델의 레이어와 의미가 같다고 해석하지 않습니다.

### 위치와 점수의 정의

`clean_positions`와 `corrupt_positions`는 각각 0부터 시작하는 **토큰 인덱스** 목록입니다. 문자 인덱스가 아닙니다. 두 목록의 길이는 같아야 하고, 각 목록에 중복 위치를 넣을 수 없습니다. 생략하면 각각의 마지막 prompt 토큰 한 개가 선택됩니다. 따라서 길이가 다른 입력에서도 묵시적으로 모든 토큰을 정렬하지 않습니다. 실제 매핑은 `token_mapping`에 반환합니다. 빈 prompt는 런타임의 BOS/EOS 한 토큰으로 대체됩니다.

`features`는 선택 모듈의 출력 마지막 축의 인덱스 목록입니다. 생략하면 전체 축을 패치합니다. 예를 들어 데모의 `mlp` 출력은 SiLU 적용 **이전** 선형 출력입니다. post-activation 뉴런을 분석한 결과로 바꾸어 부르면 안 됩니다.

측정 효과는 다음과 같습니다.

\[
E=s_{patched}-s_{corrupt},\qquad
R=\frac{s_{patched}-s_{corrupt}}{s_{clean}-s_{corrupt}}.
\]

`normalized_recovery`는 clean 점수가 corrupt 점수보다 충분히 높을 때만 계산합니다. 분모가 0에 가깝거나 음수면 `null`과 이유를 반환합니다. 유효한 값도 `[0, 1]`로 자르지 않습니다. 과도한 회복이나 역방향 효과는 실제 측정 결과일 수 있습니다. 점수는 정확도나 지능 개선율이 아닙니다.

이 구현은 입력별 국소 개입의 결과를 보여줍니다. 다른 corruption, 위치 매핑, 채점 함수 또는 입력 집합을 사용하면 다른 결론을 얻을 수 있습니다. 완전한 회로, 필요충분조건, 일반적인 의미를 확정하는 기능은 아닙니다.

## 2. 대조 데이터 기능 프로파일

`contrastive_profile`의 예제에는 `prompt`, `target`, `label`, `split`을 지정합니다.

```json
[
  {"prompt":"hello","target":" world","label":1,"split":"discovery"},
  {"prompt":"1 + 1 =","target":" 2","label":0,"split":"discovery"},
  {"prompt":"안녕","target":" 세계","label":1,"split":"holdout"},
  {"prompt":"3 + 3 =","target":" 6","label":0,"split":"holdout"}
]
```

두 split에 각각 `0`과 `1` 라벨이 모두 있어야 합니다. 목록 전체에서 앞뒤 공백을 제거한 같은 prompt 또는 **모델에 실제 전달되는 prompt 토큰 ID 시퀀스가 같은 입력**이 중복되면 거부합니다. 서로 다른 문자열이 unknown token 등으로 같은 입력이 되는 경우도 포함합니다. 의미가 같은 문장의 재서술이나 기존 모델 학습 데이터와의 중복은 자동 판별하지 않습니다.

각 prompt의 마지막 토큰 활성화를 얻은 뒤 **discovery 예제만** 사용하여 feature를 고릅니다. 선택 기준은 라벨별 평균 차이를 해당 feature의 전체 discovery 표준편차로 나눈 값의 절댓값입니다. 이는 Cohen's d나 통계적 유의확률이 아니며, p-value를 제공하지 않습니다. 분산이 없는 feature의 표준화 차이는 `null`입니다.

선택된 feature마다 다음 정보를 별도로 보고합니다.

- discovery와 holdout의 활성화 평균 차이 및 표준화 차이.
- 해당 feature를 마지막 prompt 위치에서 0으로 만든 뒤 측정한 예제별 점수 변화.
- split별 평균·최악·최대 절대 변화와 라벨별 평균 변화.
- `semantic_status: unverified_hypothesis`.

활성화와 라벨의 관계는 **상관적인 관측**입니다. 0으로 만드는 실험은 **그 개입에 대한 실제 모델 반응**입니다. 둘 중 하나만으로 특정 능력을 독립적으로 담당하는 회로라고 확정할 수 없습니다. 작은 holdout에서 방향이 유지됐다는 결과도 모든 입력에 대한 보장은 아닙니다.

## 3. 작은 ReLU SAE 학습과 저장

`train_sae`는 선택 모듈의 마지막 prompt 토큰 활성화를 수집하여 CPU에서 작은 사전을 학습합니다. train과 holdout은 각각 중복 prompt를 거부하고 두 집합도 분리하며, holdout은 optimizer에 넣지 않습니다. 중복·분리 검사는 앞뒤 공백을 제거한 문자열과 실제 prompt 토큰 ID 시퀀스를 모두 비교합니다. 후자는 활성화 수집과 같은 `_prompt_ids` 경로를 사용하므로 빈 인코딩의 BOS/EOS fallback도 반영합니다. 지문을 위해 별도 토큰 절단이나 정규화를 하지 않습니다. local generator를 사용해 seed를 고정하고 전역 PyTorch RNG를 바꾸지 않습니다.

```python
from neural_weight_lab.interpretability import train_sae, evaluate_sae

trained = train_sae(
    runtime, "mlp", train_examples, holdout_examples,
    directory="./work/sae/experiment-001",  # 아직 없는 디렉터리
    n_features=64, steps=100, l1=0.01, seed=1729,
)

measured = evaluate_sae(
    runtime, "./work/sae/experiment-001", holdout_examples,
    feature_index=3, feature_scale=0.0,
)
```

### 구조와 목적함수

train 활성화의 평균 `center`와 전체 원소 기준 RMS 편차 `scale`을 사용합니다. 차원별 표준화가 아닙니다.

\[
z=(x-center)/scale,\quad f=\operatorname{ReLU}(zW_{enc}+b_{enc}),
\quad \hat x=scale(fW_{dec}+b_{dec})+center.
\]

목적함수는 정규화한 재구성 오차와 feature 활성의 L1 항을 더한 값입니다. decoder 행의 L2 norm으로 가중한 L1 항을 사용하며 각 optimizer step 뒤 decoder 행을 단위 norm으로 정규화합니다. 고정된 learning rate `0.01`의 Adam을 사용합니다. 이 작은 참조 trainer의 선택이며 원문의 모든 최적화 기법을 구현한 것으로 보지 않습니다.

`training_curve`의 값은 해당 step의 **업데이트 이전** 목적함수입니다. 최종 재구성 수치는 마지막 업데이트 후 별도 계산합니다.

### 실제로 측정하는 지표

| 지표 | 정의 |
|---|---|
| MSE | 원래 활성화 단위에서 원소별 제곱 오차 평균 |
| 상대 제곱 오차 | 재구성 제곱 오차 합 / train center로부터의 제곱 편차 합 |
| train center 기준 설명 분산 | `1 - 상대 제곱 오차`; 음수가 될 수 있고, 분모가 거의 0이면 `null` |
| 평균 활성 feature 수 | 샘플마다 `f > 0`인 좌표 수의 평균 |
| sample dead features | 측정 표본 전체에서 한 번도 양수가 되지 않은 feature 수 |
| 실제 행동 차이 | 원래 활성화를 SAE 재구성으로 교체한 모델의 목표 점수 변화 |

SAE 재구성 교체는 마지막 prompt 위치 한 곳에만 수행합니다. 이후 teacher-forced target 위치는 교체하지 않습니다. 이 범위를 넘어 모델 전체 활성화를 SAE로 대체한 결과로 해석하면 안 됩니다.

여기서 holdout은 **SAE 학습 prompt와 문자열·토큰 입력이 겹치지 않는 표본**이라는 뜻입니다. `evaluate_sae`는 저장한 학습 지문과 둘 중 하나라도 겹치면 `training_overlap_indices`에 기록하고 `is_sae_holdout: false`를 반환합니다. 서로 다른 토큰 입력의 활성화가 같아지는 경우나 의미상 유사한 입력까지 분리했다고 보장하지 않습니다. 기존 모델이 해당 문장을 학습한 적이 없음을 보장하지 않습니다. 내장 문자 모델의 데이터는 학습 데이터와 겹치므로 기능 연결을 시험하는 데 적합하며 언어 능력 검증에 쓰지 않습니다.

## 4. feature 개입과 재구성 잔차

`evaluate_sae(..., feature_index=i, feature_scale=a)`는 원본 활성화에서 다음 변화만 더합니다.

\[
x' = x+(a-1)f_i W_{dec,i}\,scale.
\]

따라서 `feature_scale=1`이면 정확한 no-op이고 `0`이면 그 feature의 decoder 성분을 제거합니다. `x - x_hat`인 재구성 잔차를 보존하므로, feature 개입 효과와 SAE 재구성 손실을 혼동하지 않습니다. feature 효과와 별개로 순수 재구성 교체 효과도 항상 보고합니다.

이는 feature 하나에 대한 특정 입력의 작용을 관측하는 기능입니다. feature 이름·설명은 자동으로 검증되지 않으며, feature 3을 곧바로 ‘코딩 능력’ 등으로 부르지 않습니다. 필요조건, 충분조건, 자연스러운 분포에서의 효과, 여러 SAE seed의 안정성은 추가 연구가 필요합니다.

## 5. artifact 계약과 외부 사전

성공한 학습은 새 디렉터리에 다음 두 파일을 남깁니다. 기존 디렉터리는 덮어쓰지 않습니다. 학습·평가·취소 과정에서 실패하면 완료된 artifact가 생성되지 않으며 임시 디렉터리를 정리합니다.

- `nwl_sae.json`: `nwl-relu-sae-v2` manifest.
- `sae.safetensors`: float32 텐서만 담은 가중치 파일.

| 텐서 | shape |
|---|---|
| `W_enc` | `[input_width, n_features]` |
| `b_enc` | `[n_features]` |
| `W_dec` | `[n_features, input_width]` |
| `b_dec`, `center` | `[input_width]` |
| `scale` | `[1]` |

manifest에는 원본 checkpoint SHA-256, 현재 sparse edit 상태의 SHA-256, 모델·토크나이저 메타데이터 지문, backend, compute dtype, revision, 모듈 이름, normalization, activation sampling 범위, train/holdout 데이터 지문, train prompt 문자열 지문과 실제 토큰 입력 지문, PyTorch/NumPy 버전, 가중치 파일 SHA-256이 포함됩니다.

`training.prompt_sha256`은 기존의 앞뒤 공백을 제거한 문자열 지문입니다. `training.prompt_token_sha256`은 실제 prompt 토큰 ID 목록과 scheme 이름을 함께 해시한 지문이며, `training.prompt_fingerprint_scheme`은 `nwl-prompt-token-ids-v1`이어야 합니다. 모델·토크나이저 identity는 manifest의 별도 필드로 함께 묶습니다. 로더는 두 지문 목록의 개수·SHA-256 형식·고유성을 검사합니다. 문자열만 저장한 `nwl-relu-sae-v1` artifact나 scheme이 빠진 artifact는 자동 승격하지 않고 거부합니다. 토큰 분리 근거가 있는 새 artifact를 학습해야 합니다.

`load_sae`는 위 계약을 검증하며 shape·dtype·유한성·모델 identity·revision·파일 hash가 다르면 거부합니다. checkpoint를 편집한 뒤에는 새 artifact가 필요합니다. Undo로 수치를 되돌려도 revision이 바뀌므로 기존 artifact는 자동 재승인하지 않습니다. 적용 중인 외부 hook이나 환경 전체를 암호학적으로 증명하는 장치는 아니며, 외부 manifest의 학습 데이터 주장은 제공자의 선언입니다.

v0.3은 별도의 `nwl-external-sae-v1` 계약으로 **명시적 SAELens standard/ReLU F32, activation normalization 없음**을 변환합니다. `cfg.json`과 네 개 원본 텐서의 방향·bias·input centering을 검사하고 원본 설정을 보존합니다. 외부 학습 입력을 알 수 없으므로 `is_sae_holdout`과 overlap 인덱스는 `null`이며, 사용자 지정 모듈은 실제 activation 차원을 확인한 연결입니다. 프레임워크 간 hook·전처리의 동등성을 뜻하지 않습니다. 상세 계약과 수식은 [외부 SAE adapter](sae-adapters.md)를 참고하세요.

Gemma Scope, JumpReLU, gated SAE, Top-K와 모호한 legacy config는 지원하지 않습니다. bias·centering·scale·방향·학습된 레이어가 다른 사전을 단순히 텐서 이름만 바꾸어 사용할 수 없습니다. 원본 프로젝트의 라이선스와 체크포인트 조건도 별도로 확인해야 합니다. 아래 학습 상한과 외부 변환 상한은 서로 다릅니다.

## 자원 제한과 정리

| 항목 | 제한 |
|---|---:|
| 모듈 출력 | `[1, sequence, features]` 텐서 또는 plain tuple/list의 첫 텐서 |
| 모듈 호출 | forward마다 정확히 한 번 |
| 출력 전체 | 최대 4,194,304 원소 |
| feature 폭 | 최대 4,096 |
| 패칭 위치 | 최대 64개, prompt 위치만 |
| 대조 예제 | 전체 최대 64개, split마다 두 라벨 필요 |
| 대조 후보 | 최대 16개 |
| SAE train / holdout | 각각 2–64개, 고유 prompt |
| SAE latent 수 | 2–256 |
| SAE 사전 좌표 | `input_width × n_features ≤ 1,048,576` |
| SAE step | 1–1,000 |
| feature_scale | -10–10 |

PyTorch의 [forward hook API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)를 사용하며 `finally`에서 설치한 hook을 제거합니다. 모델 가중치는 바꾸지 않습니다. 모든 호출은 현재 Lab의 모델 작업 잠금 아래 실행해야 합니다. `cancel` callback은 예제 사이·hook 진입·학습 step마다 호출되며, 예외를 발생시키면 hook과 임시 artifact를 정리합니다. 이미 실행 중인 GPU kernel을 즉시 중단하는 기능은 아닙니다.

## 검증 범위

`tests/test_interpretability.py`는 실제 offline 문자 모델과 로컬에서 만든 작은 GPT-2에서 다음을 검사합니다.

- 단일 토큰 logit 전체를 패치했을 때 clean 점수와 일치하는지.
- 부분 feature 패치 점수가 독립적으로 계산한 log-softmax와 맞는지.
- target 위치 유출·잘못된 매핑·미지원 shape를 거부하는지.
- hook 안에서 예외나 취소가 발생해도 원래 모델이 복구되는지.
- holdout 라벨을 바꾸어도 discovery 후보 선택이 바뀌지 않는지.
- 실제 SAE 학습 오차, holdout 재구성, 행동 변화가 계산되는지.
- feature scale 1의 no-op, scale 0의 실측 변화, 모델 가중치 보존.
- artifact 변조, revision 변경, split 중복, 취소 시 파일 생성 방지.
- 서로 다른 문자열의 unknown-token 충돌, 실제 BOS fallback 충돌, 평가 입력의 학습 토큰 중복 표시, 구형·미확인 지문 scheme 거부.

이 테스트가 대형 모델의 의미 해석 능력이나 GPU 성능을 검증한 것은 아닙니다. 수치적·실행상 계약과 측정의 연결을 검증합니다.
