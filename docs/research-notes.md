# 연구 노트: 근거, 구현 선택, 남은 검증

초기 검토: **2026-12-07**, v0.3 추가 확인: **2026-12-08**. 논문 원문·연구팀 공개 자료·공식 API 문서만 아래 근거로 사용했습니다. 연구 결과를 그대로 재현했다는 주장이 아니라, 어떤 구현 선택에 참고했고 어디까지 구현했는지를 기록합니다. 특히 원 논문의 성능 수치는 Neural Weight Lab의 성능 수치가 아닙니다.

## v0.3 추가 검토 — 2026-12-08

v0.3은 아래 1차 자료를 검토하여 **재현 가능한 측정과 제한된 변환 계약**을 확장했습니다. 새로운 알고리즘을 소개한 사실과 그 알고리즘을 구현·재현한 사실은 구분합니다.

| 자료 | 이번 구현에 반영한 점 | 남은 경계 |
|---|---|---|
| [AI2 ARC 공식 데이터 카드와 고정 revision](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md), [원 논문](https://arxiv.org/abs/1803.05457) | 선택 label과 answerKey를 매핑하고 SHA 기반 표본 선택·출처·CC-BY-SA-4.0 표시를 보존. 조건부 선택지 합/문자/토큰 점수와 실제 정답 변경을 분리 | 자체 prompt/normalization의 64문항 subset이며 공식 전체 ARC 수치와 동일한 프로토콜을 주장하지 않음. 모델 사전학습 오염은 미확인 |
| [Gupta et al., Model Editing at Scale leads to Gradual and Catastrophic Forgetting](https://arxiv.org/abs/2401.07453), ACL Findings 2024 | 편집 직후 성공뿐 아니라 이전 목표의 점수 행렬·획득 시점 대비 손실·누적 보존을 기록 | 작은 유한 캠페인. ROME/MEMIT의 수천 회 편집 실험 재현 아님 |
| [Ma et al., More Edits, More Stable](https://proceedings.mlr.press/v306/ma26f.html), ICML 2026 | 반복 편집의 안정성을 단일 편집 성과와 구분하고 동일한 순서·조건을 고정할 필요를 검토 | StableEdit의 running-statistics normalization·whitening·warm-up은 구현하지 않음. 향후 비교 알고리즘 후보 |
| [Wang et al., The Labyrinth and the Thread](https://proceedings.mlr.press/v306/wang26ki.html), ICML 2026 | 누적 제약을 고려한 평가 필요성을 검토 | 논문의 최적화 동등성 가정이나 보존 성질을 현 projected-gradient 구현에 적용하지 않음 |
| [Liu et al., SCAN](https://arxiv.org/abs/2603.15226), 2026 preprint | 회로를 통한 편집 주장에는 실제 개입과 지식·일반 성능 보존 검증이 함께 필요함을 검토 | sparse transcoder·회로 추적·SCAN 편집 알고리즘과 논문 성능은 재현하지 않음 |
| [SAELens standard SAE 구현, 고정 commit](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py), [공통 입력 처리](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/sae.py) | standard/ReLU의 encoder·decoder·input bias 수식을 명시적으로 변환하고 독립 `functional.linear` 참조와 비교 | 사용자 지정 HF hook의 width만 확인. BOS·centering·folding 등 원래 프레임워크와의 동등성과 외부 학습 중복은 미확인 |
| [Transformers의 base_model_prefix](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model), [PyTorch nonpersistent buffer 계약](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) | 원본 checkpoint 이름과 실행 parameter를 명확히 연결하고 GPT-2의 옛 causal mask를 값까지 검사 | 임의 이름 추측이나 임의 nonpersistent buffer 수용은 하지 않음. 수정된 파생 mask는 실행 거부 |

구현과 실측은 [객관식 평가](multiple-choice.md), [누적 캠페인](campaigns.md), [외부 SAE 변환](sae-adapters.md), [ARC 참조 실행](arc-reference-validation.md), [공개 SAE 참조 실행](external-sae-reference-validation.md)에 연결됩니다. 공개 모델의 실제 결과에는 향상이 없는 지표와 비활성 특징도 그대로 포함합니다.

## v0.2의 1차 자료와 설계의 대응

| 1차 자료 | 설계에 반영한 질문 | v0.2.0의 실제 구현과 경계 |
|---|---|---|
| [ROME — Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262), Meng et al., 2022 | 사실 연관의 위치 추정과 실제 개입을 어떻게 연결하는가? | Gradient 후보와 activation patching을 실제 출력 점수에 연결합니다. ROME의 rank-one 편집과 CounterFact 재현은 구현하지 않았습니다. |
| [MEMIT — Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229), Meng et al., 2022/2023 | 여러 편집을 누적할 때 개별 성공과 보존을 어떻게 함께 측정하는가? | 원본 대비 누적 overlay를 비교합니다. MEMIT의 다중 사실 편집 공식과 대규모 편집 캠페인은 다음 단계입니다. |
| [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355), Fang et al., 2024/2025 | 보존할 지식에 대한 제약을 편집 방향에 어떻게 포함하는가? | 예제별 보존 점수 gradient의 접공간 투영을 사용합니다. AlphaEdit의 지식 표현 null-space와 다른 구성으로, 그 보존 성질을 상속하지 않습니다. |
| [CrispEdit: Low-Curvature Projections for Scalable Non-Destructive LLM Editing](https://arxiv.org/abs/2602.15823), Ikram et al., 2026 | 1차 제약 밖의 곡률과 능력 보존 비용을 어떻게 고려하는가? | 방향별 유한차분 곡률과 실측 승인 조건을 제공합니다. CrispEdit의 Gauss–Newton·K-FAC 연산자와 최적화 절차를 구현한 것은 아닙니다. |
| [Model Editing at Scale leads to Gradual and Catastrophic Forgetting](https://arxiv.org/abs/2401.07453), Gupta et al., 2024 | 반복 편집에서 이전 성공과 다른 능력이 계속 유지되는가? | 누적 변경과 최악 하락을 드러내고 복원 가능한 이력을 유지합니다. 긴 편집 시퀀스의 간섭·회복 실험은 별도로 필요합니다. |
| [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042), Zhang & Nanda, 2023/2024 | 손상 방식과 점수 정의에 따라 위치 추정이 달라지는가? | Clean/corrupt 입력, 위치 대응, 원본·손상·patch 점수와 회복 비율을 저장합니다. 한 설정의 효과를 보편적인 회로 발견으로 표시하지 않습니다. |
| [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600), Cunningham et al., 2023 | 중첩된 활성화에서 특징을 분리하고 인과 효과를 확인할 수 있는가? | 작은 SAE의 학습과 특징별 개입을 구현했습니다. 활성화 특징을 모든 scalar 가중치의 고유 의미로 바꾸어 해석하지 않습니다. |
| [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093), Gao et al., 2024 | 재구성·희소도·죽은 특징과 행동 효과를 함께 볼 수 있는가? | 이 지표들과 재구성 교체 후 출력 변화를 따로 보고합니다. 현재 학습기는 작은 ReLU SAE이며 논문의 TopK 학습이나 규모를 재현하지 않습니다. |
| [SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability](https://proceedings.mlr.press/v267/karvonen25a.html), Karvonen et al., 2025 | 재구성 같은 대리 지표의 개선이 해석의 실용성으로 이어지는가? | 재구성 지표와 행동 개입 평가를 분리합니다. 공식 SAEBench 전체 지표·데이터를 실행한 점수는 제공하지 않습니다. |
| [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), Templeton et al., 2024 | 특징 활성 사례, 해석 가설, 행동 개입을 어떻게 구분하는가? | 모델·모듈에 묶인 특징 artifact와 개입 결과를 보관합니다. Claude의 특징, 다국어 의미 분류, 대규모 사전 재현을 주장하지 않습니다. |
| [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), Ameisen et al., 2025 | 특징 간 계산 경로를 설명하는 교체 모델의 충실도를 어떻게 검증하는가? | 현재의 단일 모듈 SAE·patching에서 다음 단계로 넘어갈 검증 기준입니다. Cross-layer transcoder, attribution graph, 회로 추적은 아직 없습니다. |
| [EleutherAI lm-evaluation-harness model guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md), 공식 문서 | Adapter가 로그확률·rolling·생성 계약과 토큰 경계를 정확히 지키는가? | 실제 `LM` subclass와 로컬 task의 전체 evaluator 회귀 테스트를 제공합니다. 데이터 자동 다운로드나 모든 공개 task의 검증 완료를 뜻하지 않습니다. |
| [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/), Koehn, 2004 | 같은 예제의 수정 전후 결과를 쌍으로 재표집할 때 불확실성을 어떻게 표현하는가? | 예제별 점수 차이 평균의 paired percentile bootstrap을 구현했습니다. 원 논문의 지표·검정 전체를 복제하지 않았으며 p-value나 모집단 보증을 반환하지 않습니다. |
| [Python fractions 공식 문서](https://docs.python.org/3/library/fractions.html) | 부동소수점으로 들어온 값을 정확한 유리수로 다룰 수 있는가? | 입력 float64의 이진 값을 정확한 분수로 변환하여 작은 고정 선형식의 경계를 계산합니다. 이 라이브러리가 전체 신경망 검증을 제공하는 것은 아닙니다. |

## 평가에서 ‘좋아졌다’고 말할 수 있는 범위

`evaluation.compare_evaluation`은 원본 checkpoint와 현재 편집 전체를 같은 예제·생성 조건으로 비교합니다. 정답 문자열 일치와 token F1은 생성 결과를 채점하고, 목표 로그확률은 teacher-forced 대리 점수입니다. 두 종류의 점수는 별도 필드이며 한쪽의 개선으로 다른 쪽의 개선을 단정하지 않습니다. 자세한 정의는 [평가 문서](evaluation.md)에 있습니다.

정규화는 Unicode NFKC, 대소문자 통합, 공백 정리입니다. 정규화 일치율과 공백 기반 token F1을 공식 SQuAD 지표나 한국어 형태소 기반 지표와 동일하다고 부르지 않습니다. 프롬프트 재사용을 거부해 동일 입력의 정답 변형을 독립 표본처럼 세는 오류를 줄이지만, 서로 다른 문자열 사이의 의미적 종속성을 판정하지는 못합니다.

Bootstrap은 같은 예제의 두 결과를 함께 재표집합니다. 데이터 하나에는 구간을 만들지 않고, 작은 데이터나 변화가 모두 같은 데이터에는 해석상 경고를 붙입니다. 구간은 해당 데이터와 재표집 가정에 조건부입니다. 그룹을 많이 비교할 때의 다중 비교 보정, 분포 이동 보증, holdout을 반복 사용한 선택 편향 보정은 구현하지 않았습니다. 표본이 작을 때 좁은 구간이 나와도 광범위한 무손상을 뜻하지 않습니다. 이는 위 Koehn의 재표집 아이디어를 현재의 예제 평균 차이에 적용한 설계이며, 논문의 통계 결과를 이 코드의 결과로 가져오지 않습니다.

저장소의 합성 예제는 기능 확인용입니다. 알려진 데모 학습 코퍼스와의 일치 검사는 그 코퍼스의 문자 그대로의 중복만 찾습니다. 외부 모델의 사전학습 데이터 오염이나 의미가 같은 문제를 검출했다고 해석하면 안 됩니다.

## 국소 편집에서 holdout까지의 경계

`optimize_guarded`의 보존 조건은 제공된 예제의 **점수 gradient와 실측 점수**에 기반합니다. 탐색은 target·preserve 데이터만 사용하고, 선택을 마친 후보 하나를 holdout으로 승인하거나 거부합니다. 실패한 holdout을 보고 그 호출 안에서 다시 step을 탐색하지 않습니다. 반복 호출에서 같은 holdout을 재사용하는 행동까지 독립 평가로 만들지는 못합니다.

방향별 곡률은 dtype 반올림을 반영한 유한차분입니다. 수치 오차·step 선택에 영향을 받는 추정치이며 Hessian의 전역 경계나 저곡률 공간의 완전한 분해가 아닙니다. AlphaEdit와 CrispEdit가 제기하는 보존·곡률 문제를 작은 실험 범위에서 다룬 것이며, 각 알고리즘과 동등한 구현이나 보증은 아닙니다. 다음 비교에는 논문별 편집 정의, 보존 데이터, 실제 task metric을 일치시킨 실험이 필요합니다.

## SAE 특징과 회로 설명의 경계

현재 SAE는 한 모듈의 활성화를 재구성하는 작은 reference 구현입니다. 재구성 오차가 낮아도 특징 의미가 정확하거나 모델 행동이 충분히 설명되었다고 결론 내리지 않습니다. 원본 활성화를 재구성으로 바꾼 결과와 잔차를 유지한 특징 개입 결과를 함께 측정하는 이유입니다. [SAEBench](https://proceedings.mlr.press/v267/karvonen25a.html)는 대리 지표와 해석의 실용성을 구분해야 하는 근거이며, [Circuit Tracing 방법론](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)은 교체 모델과 개입 검증을 추가할 다음 단계를 보여 줍니다.

현재의 특징 단위 개입, contrastive 연관성, zero-ablation은 서로 다른 증거입니다. 이들만으로 모든 특징의 충분성이나 회로의 완전성을 입증하지 않습니다. 자동 생성한 의미 설명을 검증된 라벨로 저장하는 기능도 없습니다. 외부 SAE·transcoder 통합은 모델 revision·모듈·activation 규격·라이선스·교체 충실도를 먼저 확인해야 합니다.

## 정확한 인증이 성립하는 작은 명제

[certificates.py](../neural_weight_lab/certificates.py)의 명제는 다음과 같습니다. 고정된 활성화 벡터 `h`, 고정된 bias `b`, 선택한 좌표 집합 `S`를 가진 선형식 `z = W h + b`를 생각합니다. `S`에 속한 각 가중치만 독립적으로 최대 `epsilon`만큼 변하고 다른 값은 고정합니다. 선택한 출력 `c`와 다른 출력 `j` 사이 margin의 하한은 다음과 같습니다.

```text
m_j = (W_c - W_j) · h + b_c - b_j
r_i = epsilon × sum(|h_k| for (i, k) in S)
lower_j = m_j - r_c - r_j
```

모든 `lower_j > 0`이면 지정한 구간 전체에서 `c`가 유일한 최댓값입니다. 이 식은 고정된 선형식과 독립 좌표 구간에서 직접 얻는 경계입니다. 구현은 float64로 변환된 입력의 정확한 이진 유리수에 대해 모든 margin과 부등식 판정을 계산합니다. 사람이 보는 소수는 근사 표시이고, 정확한 분수 문자열도 보관합니다. 예를 들어 입력 `0.1`은 십진수 `1/10`과 동일하다고 가정하지 않습니다. 변환 의미는 위 [Python 공식 문서](https://docs.python.org/3/library/fractions.html)와 같습니다.

`certify_frozen_head`는 내장 데모의 공유되지 않은 마지막 Linear head에서 관측한 `h`에만 이 명제를 연결합니다. 결과에는 prompt·위치·revision, 관측한 출력과 정확한 선형식의 최댓값 일치 여부, 가정과 회로 해시가 포함됩니다. 경계를 만족하지 않으면 `unknown`으로 보고하며, 별도의 실제 모델 실패 증거로 표시하지 않습니다.

**이 명제에 포함되지 않는 것:** 부동소수점 추론의 반올림, upstream 가중치 변화로 인한 `h`의 변화, 공유 embedding/output 가중치, 다른 입력, 다음 토큰 이후의 생성 경로, 모델 전체의 능력 보존. 따라서 이 기능은 제한된 조건의 정확한 인증이며 전체 모델의 무손상 보증이 아닙니다.

## 후속 실험이 통과해야 하는 조건

| 다음 단계 | 공개할 수 있는 결과의 최소 조건 |
|---|---|
| 실제 GPU·큰 모델 | 모델·revision·장치·실제 peak 메모리·시간을 기록하고 OOM·취소 후 상태 복구를 확인. 현재 메모리 추정치를 실측 peak로 바꾸어 표시하지 않음 |
| GGUF·packed quantization | 스케일·블록을 보존하는 decode/edit/requantize 계약과 round-trip 오차, 편집 후 실제 추론의 일치 여부 검증 |
| 코드 정답 평가 | 검토된 격리 실행기, 제한된 자원·시간·파일·네트워크 권한, 재현 가능한 채점 계약 확보. 현재 호스트에서는 생성 코드를 실행하지 않음 |
| 외부 SAE·회로 | artifact 출처·라이선스·모듈 계약을 검증하고 교체 모델 충실도와 실제 개입을 평가한 뒤 그래프 해석을 제공 |
| 의미 라벨 | 발견에 사용하지 않은 예제와 반례, 여러 입력·seed·모델 상태에서 의미 가설을 검증하고 불확실성을 기록 |
| 장기 편집·전역 보증 | 반복 편집의 독립 회귀 평가와 정확히 정의한 입력·변경 영역이 필요. 전체 능력 보존이나 임의 변경 결과의 완전 예측은 여전히 미해결 |

실행 가능한 기능의 상태와 우선순위는 [연구 로드맵](research-roadmap.md), 구체적인 테스트와 환경은 [검증 기록](validation.md)을 참고하세요.
