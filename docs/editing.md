# 조건부 편집과 방향별 실험

v0.2는 **수정할 후보를 계산하는 단계**와 **측정 결과가 조건을 통과한 후보만 적용 가능하게 하는 단계**를 연결합니다. 목표는 지정한 데이터에서 관측 가능한 편집 효과와 부작용을 비교하는 것입니다. 모든 능력에 대한 비손상 보증이나 새로운 지능의 생성은 주장하지 않습니다.

## 왜 평균과 teacher forcing만으로 판단하지 않는가

모델 편집의 통상적인 국소 평가가 일반 능력 저하와 반복 편집의 간섭을 충분히 드러내지 못한다는 연구가 있습니다. [Li et al., NeurIPS 2024](https://arxiv.org/abs/2410.18785)는 편집 후 일반 벤치마크를 함께 측정했습니다. [Yang et al., ACL 2025](https://aclanthology.org/2025.acl-long.745/)는 실제 QA 평가에서 정답 토큰을 계속 공급하는 teacher forcing이 결과를 과대평가하는 문제를 분석했습니다. [Liu et al., 2026](https://arxiv.org/abs/2601.17343)는 기존 locality 평가의 민감도와 해석 문제를 검토했습니다.

이 논문들이 본 구현의 성능을 검증한 것은 아닙니다. 여기서는 평가 설계에 반영하여 다음을 구분합니다.

- 편집 방향 계산: 미분 가능한 목표 토큰 평균 로그확률.
- 편집 승인 조건: 각 보존 예제와 각 그룹의 **실측 점수 하락 한도**.
- 독립 입력 확인: 방향과 step 선택에 사용하지 않은 holdout을 마지막에 한 번 검사.
- 실제 태스크 성능: 별도 [평가 모듈](evaluation.md)의 자유 생성·정답 비교로 확인.

로그확률의 `0.001` 변화는 정확도 `0.1%p`라는 의미가 아닙니다. 여러 지표가 일치하는지 실제 데이터로 확인해야 합니다.

## `optimize_guarded`: 측정 기반의 조건부 편집

```python
proposal = runtime.optimize_guarded(
    target_examples=[{"prompt": "hello", "target": " blue"}],
    preserve_examples=[{"prompt": "1 + 1 =", "target": " 2", "group": "arithmetic"}],
    holdout_examples=[{"prompt": "the sky is", "target": " blue", "group": "facts"}],
    tensor="head.weight",
    step_size=0.01,
    max_parameters=128,
    max_preserve_drop=0.001,
    max_holdout_drop=0.001,
    min_target_gain=0.0,
    max_backtracks=8,
)
if proposal["accepted"]:
    workspace.apply_changes(proposal["changes"], expected_revision=proposal["revision"])
```

예시는 데모 실행법이며 학습 데이터와 겹치는 합성 문장입니다. 데이터가 분리되어 있다는 프로그래밍 검사는 사전 학습 데이터와의 독립성까지 입증하지 않습니다.

### 계산과 적용 조건

1. target, preserve, holdout의 입력 프롬프트 중복을 먼저 검사합니다. NFKC 정규화, 대소문자 통합, 연속 공백 제거 후 동일한 프롬프트는 같은 집합 안에서도 거부합니다. 정답만 바꾼 동일 입력을 독립 holdout으로 취급하지 않습니다. 의미가 비슷한 paraphrase나 숨겨진 학습 오염은 검출하지 못합니다.
2. 선택한 텐서에서 target 평균 점수의 절대 기울기가 큰 좌표를 최대 4,096개 선택합니다.
3. 각 preserve 예제의 기울기를 별도 행으로 만들고 SVD로 행공간을 계산합니다. target 기울기를 그 영공간으로 투영합니다. 이 단계의 제약은 **현재 위치에서의 1차 점수 제약**입니다.
4. `step_size`를 L2 반지름으로 사용합니다. 후보 값을 파일의 실제 F16/BF16/F32/F64로 반올림한 후, 실제 변경의 L2 norm이 해당 trial의 반지름 이내인지 검사합니다. 수치 연산 오차에 대해 상대 `1e-5`와 절대 `1e-12`의 비교 여유만 둡니다.
5. 후보를 실행 모델에 임시 적용하고 target과 preserve를 재평가합니다. target 이득이 `min_target_gain`보다 **엄격하게 커야** 하고 모든 preserve 예제와 그룹이 `max_preserve_drop` 한도를 통과해야 합니다. 평균이 좋아도 한 예제가 한도를 넘게 나빠지면 탈락합니다.
6. 실패 시 반지름을 절반으로 줄여 backtracking합니다. `max_backtracks=8`이면 최초 후보를 포함하여 최대 9번 검사합니다. 모두 dtype에서 0 변화로 반올림되면 중단합니다.
7. 선택된 후보 하나에 대해서만 holdout의 원래 점수와 수정 후 점수를 비교합니다. 한 예제나 그룹이라도 `max_holdout_drop`을 넘게 하락하면 후보 전체를 거부합니다. **그 holdout을 보고 다시 step을 조절하지 않습니다.**
8. 통과한 경우에만 `accepted=true`와 원자적 적용에 필요한 `changes`를 반환합니다. 탈락한 결과의 `changes`는 항상 비어 있습니다. 실행 모델은 성공·실패·취소와 무관하게 원래 값으로 복구합니다.

`line_search`에는 각 반지름, 실제 L2 변경량, 목표 점수 변화, 보존 예제·그룹의 최악 변화, 탈락 이유가 들어 있습니다. `target_report`, `preserve_report`, `holdout_report`에는 전체 예제별 결과가 있습니다. 원본 체크포인트와 현재 overlay는 이 과정에서 변경하지 않습니다.

holdout 승인 조건은 유한한 표본에 대한 경험적 조건입니다. 사용자가 결과를 보고 같은 holdout으로 여러 번 후보를 다시 만들면 선택 편향이 생깁니다. 반복 편집에는 새로운 독립 평가와 이전에 변경한 기능에 대한 회귀 평가를 추가해야 합니다. 프로그램은 데이터 재사용을 통계적 독립성으로 바꾸어 보장하지 않습니다.

## `directional_sensitivity`: 전체 기울기 없이 방향별 분석

```python
result = runtime.directional_sensitivity(
    examples=[{"prompt": "hello", "target": " blue"}],
    tensor="head.weight",
    coordinates=[{"indices": [4, 0], "direction": 1.0}],
    probe_size=0.005,
    step_size=0.01,
)
```

지정한 좌표의 방향 벡터를 L2 norm 1로 정규화합니다. 기준 점수, 양·음 probe, 별도 test step의 실제 점수를 측정합니다. 최대 4,096개 좌표만 보관하고 복구하므로 선택 텐서 전체의 gradient나 복구용 복사본을 만들지 않습니다. 텐서의 gradient 분석 상한 4,194,304 원소를 넘어도 이 경로는 사용할 수 있지만, **모델 전체를 실행하는 데 필요한 메모리와 전체 모델 파라미터 상한은 여전히 적용됩니다.**

방향을 `u`, dtype 반올림 이후의 양·음 유효 step을 각각 `b > 0`, `-a < 0`, 해당 점수 차이를 `Δ+`, `Δ-`라 하면 다음을 계산합니다.

\[
f'(0) \approx \frac{a}{a+b}\frac{\Delta_+}{b}
              - \frac{b}{a+b}\frac{\Delta_-}{a},
\qquad
f''(0) \approx \frac{2}{a+b}\left(\frac{\Delta_+}{b}+\frac{\Delta_-}{a}\right).
\]

test step의 실제 투영 길이 `t`에 대해 `f'(0)t`와 `f'(0)t + f''(0)t²/2`를 실제 점수 변화와 비교합니다. 이 값은 유한 차분 근사이며 Hessian의 정확한 계산이 아닙니다. 특히 작은 probe의 2차 차분은 부동소수점 잡음에 민감합니다.

BF16/F16 반올림은 변경량을 0으로 만들거나 다중 좌표의 방향을 바꿀 수 있습니다. 실제 변경 벡터에서 방향 `u`와 직교하는 성분을 측정하며, 그 크기가 `max(1e-12, 실제 L2 norm × 1e-5)`를 넘으면 1차·2차 예측을 제공하지 않습니다. 양·음 probe가 기준점을 둘러싸지 못해도 예측을 제공하지 않습니다. 이때도 실제 개입 결과와 이유는 반환합니다. `prediction_available=false`와 `null`을 0이라는 예측으로 읽으면 안 됩니다.

순전파만으로 파라미터 방향을 관측한다는 설계는 [MeZO, Malladi et al., NeurIPS 2023](https://arxiv.org/abs/2305.17333)와 연결되는 방향입니다. 여기서는 MeZO의 무작위 전체 파라미터 최적화기를 구현했다고 주장하지 않습니다. 사용자 지정 sparse 방향의 수치적 진단을 구현했습니다.

## 메모리 예산과 오류 복구

`runtime.resource_estimate(tensor=None, analysis="inference", selected_parameters=1)`는 모델을 로드하지 않고 체크포인트 메타데이터에서 실행 dtype에 따른 파라미터 메모리와 일부 분석 버퍼를 계산합니다. `analysis`는 `inference`, `gradient`, `directional`, `guarded`입니다. CUDA를 요청한 경우 [PyTorch의 `mem_get_info`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.mem_get_info.html)를 통해 당시 free/total 메모리도 함께 표시합니다.

```powershell
$env:NWL_MEMORY_BUDGET_MB = "16000"
$env:NWL_DEVICE = "cuda"
```

이 예산은 알려진 파라미터·분석 버퍼의 계획값을 제한합니다. attention/activation, autograd 저장값, 로딩·자료형 변환 중간값, allocator 단편화는 포함하지 않아 **실제 peak RAM/VRAM 상한을 보장하지 않습니다.** 반대로 tied tensor 중복이나 guarded 분석의 최대 64개 보존 행 예약 때문에 일부 항목은 실제보다 크게 계산될 수 있습니다. 기본값은 예산 미설정이며 기존 모델·텐서 크기 상한은 유지합니다.

CUDA 검사에서는 시스템 free 메모리와 현재 프로세스의 재사용 가능한 캐시를 합쳐 알려진 추가 버퍼를 비교합니다. PyTorch의 [메모리 관리 문서](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)처럼 `allocated`와 `reserved`는 서로 다른 값입니다. 캐시를 비웠다는 이유로 실행 중인 tensor 메모리가 사라졌다고 가정하지 않습니다.

모델 로드 또는 revision 동기화가 실패하면 부분적으로 초기화된 실행 모델을 버립니다. 이후 요청은 체크포인트와 기존 workspace 편집으로부터 다시 로드합니다. 성공적으로 로드한 모델의 임시 개입 중 예외나 취소가 발생한 경우에는 저장한 좌표를 `finally`에서 복구합니다. 취소는 예제·실험 경계의 협력적 취소이며 이미 실행 중인 GPU kernel을 강제로 중단하지 않습니다.

## 검증 범위와 남은 작업

- 실제 오프라인 모델에서 방향 미분을 autograd와 비교하고, 실제 편집 적용값과 예측 실측값이 일치하는지 확인합니다.
- 알려진 2차 함수에서 방향 곡률을 확인합니다.
- 평균 점수가 같아도 개별 예제가 나빠지는 경우 거부하는지 검사합니다.
- backtracking으로 더 작은 유효 후보를 찾고 holdout 실패 후 다시 탐색하지 않는지 검사합니다.
- BF16의 0 변화·방향 이탈, 예외·취소 시 복구, 중복 데이터, 메모리 예산을 검사합니다.
- CUDA 메모리 API의 게이트 로직은 mock으로 검사합니다. 실제 GPU·대형 LLM의 속도/메모리 성능 검증은 별도 작업입니다.

다중 장치 실행, activation checkpointing, 블록별 device streaming, 임의 모델 구조의 곡률·전역 보증은 구현된 것으로 표시하지 않습니다. 유한 표본의 조건 통과를 정형 검증이라고 부르지 않습니다.

## 한정된 증명: 고정 활성화 선형 회로 경계

`certificates.certify_frozen_head`는 위 경험적 승인 조건과 별개의, 범위가 매우 좁은 수학적 검사를 제공합니다. **내장 데모의 마지막 `head` 선형층, 현재 프롬프트의 마지막 위치에서 관측한 활성화 벡터 하나, 지정한 가중치 좌표의 독립적인 실수 구간**에만 적용합니다.

```python
from neural_weight_lab.certificates import certify_frozen_head

bound = certify_frozen_head(
    runtime, prompt="hello", coordinates=[[0, 0], [0, 1]], epsilon=0.001,
)
```

검사할 명제는 다음과 같습니다.

> 관측한 벡터 `h`와 bias 및 나머지 가중치를 정확히 고정하고, 선택한 각 `W[i,j]`가 독립적으로 현재 값의 `±epsilon` 실수 구간 안에서 움직인다면, 정확한 실수 연산으로 계산한 `W h + b`의 현재 1위 출력이 엄격하게 1위를 유지하는가?

현재 1위 출력을 `k`, 경쟁 출력을 `j`라 하면 기준 margin은 `m(k,j) = z[k] - z[j]`입니다. 행 `i`에서 선택한 좌표 집합을 `S(i)`라 하고

\[
r_i = \epsilon \sum_{p\in S(i)} |h_p|
\]

라 두면 구간 전체에서 pairwise margin의 최솟값은 정확히

\[
m_{\min}(k,j) = m(k,j)-r_k-r_j
\]

입니다. 각 선택 좌표가 서로 독립적이고 식이 그 좌표에 대해 affine이므로, 각 항의 부호에 맞는 구간 끝점을 고르면 이 하한에 도달합니다. 모든 경쟁 출력에 대해 이 값이 **엄격히 양수**인 경우에만 `status="certified"`를 반환합니다. 0이거나 음수인 경계가 하나라도 있으면 `status="unknown"`입니다. 후자는 전체 모델이 위험하다거나 실제 부동소수점 출력이 반드시 변한다는 주장이 아닙니다.

계산에서는 저장된 유한 float 값과 관측한 활성화를 [Python `Fraction.from_float`](https://docs.python.org/3/library/fractions.html)의 정확한 이진 유리수로 변환합니다. 기준 logit, 구간 반경, margin과 부호 비교는 모두 유리수 산술로 처리합니다. `lower_bound_exact`와 `minimum_margin_exact`가 판정의 근거이며, `*_approx`는 표시용입니다. 표시값이 float64 범위를 넘으면 `null`이며 정확한 유리수 판정은 유지합니다. 예를 들어 float `0.1`은 유리수 `1/10`으로 바꾸어 반올림하지 않고 그 float의 정확한 이진 값을 사용합니다.

이 증명의 **전제와 제외 범위**를 함께 읽어야 합니다.

- 숨겨진 활성화 `h`는 한 번 실행해 관측한 값으로 고정합니다. 앞쪽 레이어나 입력을 바꾸면 이 증명은 적용되지 않습니다.
- 실제 forward의 부동소수점 누적 오차를 포괄하는 증명이 아닙니다. 실제 greedy 1위와 정확한 affine 1위를 함께 기록하며, 실제 1위의 엄격한 margin을 증명하지 못하면 `unknown`입니다.
- dtype 반올림으로 저장한 변경값이 지정한 실수 box 밖으로 나간 경우에는 적용되지 않습니다.
- 다음 토큰 하나의 고정 선형 회로에 대한 명제입니다. 이후 생성 토큰, 다른 프롬프트, 전체 모델의 정확도나 능력 보존은 포함하지 않습니다.
- 일반 Transformers, tied embedding, hook으로 변경한 회로는 거부합니다. 데모 head가 실제 마지막 출력과 일치하고 한 번 호출되었는지, head weight의 storage가 다른 파라미터와 공유되지 않는지 확인합니다.
- 행렬 65,536 원소, 출력 1,024개, 변경 좌표 4,096개까지로 제한합니다. 실제 기본 데모는 이보다 작습니다.

`certify_affine_box`의 작은 예제는 모든 box 꼭짓점을 정확한 유리수로 열거한 결과와 경계를 비교합니다. 경계가 0인 경우의 거부, 매우 큰 유리수, 예외 시 hook 해제도 검사합니다. 이는 구현한 유한 affine 명제의 단위 검증이며 범용 신경망 검증기를 구현했다는 뜻은 아닙니다.
