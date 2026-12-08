# 분석 설계와 재현성 · v0.2

## 데이터 흐름

```mermaid
flowchart TD
    A["원본 SafeTensors"] --> B["mmap + sparse overlay"]
    B --> C["부분 가중치 보기와 편집"]
    B --> D["실행 모델 동기화"]
    C --> B
    D --> E["임시 개입과 실측"]
    E --> F["원상복구"]
    E --> G["입력·결과·지문·패치 저장"]
    B --> H["별도 체크포인트 export"]
```

하나의 API 프로세스는 하나의 작업 중인 체크포인트를 가집니다. workspace의 원본 파일과 sparse overlay가 현재 가중치의 기준이며, 런타임은 revision이 바뀌면 실행 모델에 동기화합니다. 실험의 임시 변경은 overlay·Undo 이력에 적용하지 않습니다.

실행 모델은 기본 float32이며, 원본 체크포인트에 F64 텐서가 있으면 전체 모델을 float64로 구성합니다. 파일 저장 dtype과 실행 dtype은 별도로 취급합니다. F16/BF16 가중치도 참조 실행에서는 float32로 계산하므로, 다른 추론 엔진의 저정밀도 커널과 결과가 비트 단위로 같다는 의미는 아닙니다. 실험 기록의 `runtime_provenance`에 실행 dtype과 장치를 남깁니다.

## 실행과 작업 상태

| 경로 | 실행 방식 |
|---|---|
| 기존 `/api/predict`, `/api/evaluate`, `/api/sensitivity`, `/api/optimize` 등 | 요청 안에서 측정하고 결과와 실험 ID를 반환하는 동기 API |
| `/api/jobs` | 데이터 평가, 방향별 실험, guarded 편집, 활성화 패칭, 대조 프로파일, SAE, 선형 회로 경계를 순차 worker에 제출 |
| `/api/jobs/{id}` 및 `/cancel` | 모델 작업 잠금을 기다리지 않고 상태 조회·취소 요청 처리 |

`Lab.lock`은 실행 모델의 동기화·임시 개입·복구·기록을 직렬화합니다. 새 job은 제출 시와 실제 실행 직전에 모델 세션·revision을 검사합니다. 다른 체크포인트로 바뀌었거나 revision이 달라졌다면 오래된 요청을 실행하지 않습니다. job이 대기하거나 실행 중이면 편집·모델 변경·기존 동기 분석은 `409`로 거부합니다. 모델 상태를 읽는 경로도 잠금 경합 시 기다리는 대신 응답하므로, 장기 실험 뒤에 숨은 편집이나 조회 요청이 쌓이지 않습니다.

기본 queue는 활성 작업 최대 8개, 세션 내 작업 상태 최대 64개를 보관하며 worker는 한 개입니다. 취소는 예제·생성 토큰·실험 단계·SAE step 사이의 **협력적 취소**입니다. 이미 실행 중인 GPU kernel이나 thread를 강제로 죽이지 않습니다. 임시 가중치와 hook의 정리가 끝나야 `cancelled` 상태가 됩니다. 완료된 결과가 저장된 뒤 도착한 취소는 성공한 실험을 취소된 것으로 바꾸지 않습니다.

작업 상태는 서버 메모리에 있으므로 재시작 후 재개되지 않습니다. 완료된 실험 journal, 가중치 snapshot, SAE artifact는 파일로 남습니다. Python API를 직접 사용할 때는 호출자가 같은 런타임의 동시 작업을 직렬화해야 합니다.

## 1. 파일과 편집

SafeTensors는 8바이트 헤더 길이, JSON 메타데이터, 연속된 텐서 데이터로 구성됩니다. 엔진은 dtype, shape, offset, 총 파일 길이, 중복 키, 겹침·빈 영역을 검증합니다. sharded index의 파일 경로는 체크포인트 밖으로 벗어날 수 없습니다.

원본은 read-only mmap입니다. 편집 시 `{tensor: {flat_index: rounded_value}}` overlay와 변경 전후 값을 저장합니다. 화면과 런타임은 원본 + overlay를 읽습니다. 변경 묶음 전체가 검증된 후 한 번에 commit하므로, 마지막 셀에서 오버플로가 나도 앞부분만 바뀌지 않습니다.

BF16은 float32 비트에서 round-to-nearest, ties-to-even으로 변환합니다. NaN/Infinity는 기존 파일에서 읽을 수 있지만 새 값으로 입력할 수 없습니다. 현재 창 통계는 유한값만을 대상으로 하고 범위를 명시합니다.

패치는 원본 shard의 SHA-256과 편집 전 값을 검증합니다. `apply_patch`는 기존 overlay와 충돌하면 중단합니다. 조건부 제안 적용은 별도 `apply_changes`로 현재 값과 revision을 검증하고 한 Undo 단위로 저장합니다.

원본 지문에는 shard 파일명, 파일 크기와 내용 SHA-256이 포함됩니다. 파일명을 바꾼 체크포인트도 다른 지문으로 취급합니다. 활성 overlay는 최대 250,000셀, Undo 이력은 누적 변경 셀 250,000개 및 변경 묶음 1,000개로 제한합니다. 한도를 넘는 변경은 기존 이력을 삭제하지 않고 거부합니다.

export는 임시 파일/디렉터리에 원본을 복사하고 변경 위치의 바이트만 덮어쓴 뒤 새 목적지에 게시합니다. 전체 모델을 Python 배열 하나로 만들지 않습니다. 지원하는 config/tokenizer 자산만 함께 복사하며 임의의 스크립트나 자격 증명 파일은 복사하지 않습니다.

단일 `.safetensors` 목적지에는 가중치만 내보냅니다. 디렉터리 목적지에서는 shard 구조와 명시된 지원 목록의 metadata를 보존합니다. 모델 실행에 별도 사용자 파일이나 지원 목록 밖의 tokenizer 자산이 필요한 경우 이를 자동으로 복제하지 않습니다. 원격 모델 코드와 pickle 체크포인트 실행은 지원하지 않습니다.

## 2. 점수와 독립 평가

프롬프트 `x`와 목표 토큰열 `y=(y₁,…,yₘ)`에 대해:

\[
S(\theta;x,y)=\frac1m\sum_{t=1}^{m}\log p_\theta(y_t\mid x,y_{<t}).
\]

토큰마다 목표 prefix를 제공하는 teacher forcing입니다. 여러 예제는 예제별 평균 점수를 다시 평균합니다. 토큰 수가 긴 예제에 더 큰 가중치를 주지 않습니다. 그룹 집계도 같은 점수의 요약입니다.

v0.2의 별도 평가 모듈은 greedy로 실제 생성한 답에 대해 `exact_match`, `normalized_exact_match`, 공백 토큰의 multiset `token_f1`도 측정합니다. 이 세 지표는 0–1 범위이며 로그확률과 단위가 다릅니다. 정답 길이에 맞춰 생성 답을 잘라내지 않고 생성 길이·중단 문자열·정규화 규칙을 결과에 고정합니다.

JSON/JSONL의 각 예제에는 `edit`, `validation`, `holdout`을 명시합니다. 정규화한 중복 prompt는 분할과 정답이 달라도 거부하며 대체 정답은 `answers`로 묶습니다. 이 검사는 제공된 데이터 안의 중복에 한정되며 패러프레이즈나 숨겨진 사전 학습 데이터를 확인하지 못합니다. 알려진 데모 학습 코퍼스와 겹치는 예제는 따로 표시합니다.

원본 체크포인트와 **현재 누적 편집 전체**를 같은 예제로 비교합니다. 원본 측정 중에는 실행 모델의 편집된 좌표만 임시 복원하고, `finally`에서 현재 상태로 되돌립니다. 예제별·그룹별 변화, 최악 변화, 개선/악화 표본 수와 paired bootstrap 구간을 제공합니다. 작은 표본·퇴화 구간·한 예제뿐인 그룹의 한계를 함께 반환합니다. 같은 문서나 대화에서 파생된 표본의 군집 의존성과 다중비교는 자동 해결하지 않습니다.

선택적 `lm-evaluation-harness` adapter는 실제 `LM` 인터페이스의 loglikelihood, rolling loglikelihood, greedy generation을 연결합니다. harness의 로그확률은 **합**, 일반 앱 점수는 **평균**입니다. 토큰화 경계·길이·생성 옵션을 명시적으로 검증하고 adapter를 모델 revision에 묶습니다. 생성 코드 sandbox나 외부 벤치마크 전체 실행까지 제공하는 것은 아닙니다. 형식·통계·호환 범위는 [평가 설계](evaluation.md)를 참고하세요.

## 3. 미분과 방향별 실측

선택 파라미터 `w`의 autograd 기울기 `g=∂S/∂w`를 계산합니다. 요청한 `δ`를 체크포인트 dtype에 반영해 `δ_eff=cast(w+δ)-w`를 구합니다.

\[
\widehat{\Delta S}=g\delta_{eff},\quad
\Delta S_{measured}=S(w+\delta_{eff})-S(w).
\]

두 값과 절대 오차를 같이 저장합니다. `finally`에서 실행 모델의 정확한 원래 텐서를 복구합니다. 작업 중인 checkpoint overlay와 Undo 이력은 분석 때문에 바뀌지 않습니다.

가중치 값이 출력에 미치는 미분은 그 입력·목표·모델 상태에 관한 국소적 값입니다. 의미 해석의 정답으로 취급하지 않습니다. 효과가 0인 것도 특정 예제에서의 결과입니다.

새 `directional_sensitivity`는 사용자가 지정한 최대 4,096좌표의 방향을 따라 기준·양/음 probe·test step을 순전파로 측정합니다. 선택 텐서 전체의 gradient와 복구용 전체 복사본을 만들지 않습니다. dtype 반올림 후 실제 step이 비대칭일 수 있으므로 유효 step으로 1차·2차 유한 차분을 계산합니다. 반올림으로 방향이 바뀌거나 양/음 probe가 기준점을 둘러싸지 못하면 예측은 `null`로 남기고 실측과 이유를 반환합니다. 수치 차분 곡률을 정확한 Hessian으로 부르지 않습니다.

자원 추정은 모델 파라미터와 알려진 분석 버퍼의 크기를 계산하고 `NWL_MEMORY_BUDGET_MB`와 CUDA 가용 메모리 검사를 지원합니다. activation·attention·로딩 임시값·allocator 단편화를 포괄하는 peak RAM/VRAM 보증은 아닙니다. 모델 로드나 revision 동기화가 실패하면 부분 실행 모델을 버리고 다음 요청에서 다시 구성합니다. 수식·제한·오류 복구는 [편집 설계](editing.md)에 정리했습니다.

## 4. 후보와 내부 활성화 개입

- 후보 탐색: 선택한 텐서에서 `|∂mean(S)/∂w|` 순으로 정렬합니다. 절대값이 크다고 가중치를 늘리는 것이 좋은 것은 아니므로 부호도 반환합니다.
- Ablation: 지정한 2D window를 0으로 바꾼 후 같은 예제를 재평가합니다. 이는 해당 조건에서 제거의 효과이며, 기능의 유일한 위치나 충분조건을 증명하지 않습니다.
- 활성화: 실제 forward hook이 관측한 텐서의 shape·평균·표준편차·최솟값·최댓값을 표시합니다. 통계는 활성화를 float32로 변환한 후 앞쪽 최대 65,536원소에서 계산하며 표본 범위를 명시합니다. 전체 활성화 자체를 생성할 때의 메모리 사용량을 이 표본 수로 제한하는 것은 아닙니다. 자동 의미 라벨은 붙이지 않습니다.
- SVD: 가중치 행렬의 수치적 singular direction과 근사 오차를 보여줍니다. 방향이 사람의 개념에 해당하는지 입증하지 않습니다.

v0.2에는 다음 입력 의존적 프로토콜을 추가했습니다.

| 프로토콜 | 관측·개입 범위 |
|---|---|
| Activation patching | clean prompt만으로 얻은 활성화를 corrupted prompt의 지정 위치·feature에 이식하고 clean/corrupt/patched 점수 비교 |
| 대조 프로파일 | discovery 라벨과 활성화의 관계로 후보를 고른 뒤, holdout 관측 관계와 feature별 실제 zero-ablation 효과를 분리하여 보고 |
| ReLU SAE | train 활성화로 작은 사전 학습 후, 별도 holdout의 재구성·희소도·실제 모델 교체 효과를 측정 |
| SAE feature 개입 | 원본 활성화에 특정 decoder 성분의 변화만 더해 재구성 잔차를 보존하고 출력 점수 변화 측정 |

패칭의 기본 위치는 각 prompt의 마지막 토큰이며 실제 매핑을 반환합니다. 정답 토큰 위치를 이식하지 않습니다. 정규화 회복률은 clean 점수가 의미 있게 높을 때만 계산하며 음수·0 분모를 회복률로 표시하지 않습니다. 대조 후보 선택에 holdout을 사용하지 않고, 그 라벨을 바꾸어도 discovery 후보가 바뀌지 않습니다.

SAE는 마지막 prompt 토큰에서 수집한 활성화에 한정된 작은 선형 ReLU 구현입니다. feature 번호를 검증된 의미로 이름 붙이지 않습니다. 재구성 오차가 작다고 의미가 분리됐거나 모델 행동이 보존됐다고 결론내리지 않으며 행동 변화도 별도로 측정합니다. 모든 개입 hook은 성공·오류·취소 후 제거합니다. 지원 shape, 학습 계약, 외부 SAE 호환 범위는 [해석 실험](interpretability.md)에 정리했습니다.

## 5. 조건부 편집 제안

선택 텐서에서 목표 기울기가 큰 최대 4,096개 좌표를 선택합니다. 목표 기울기를 `g`, 보존 예제 각각의 점수 기울기를 행으로 쌓은 행렬을 `A`라 하면, SVD로 `A`의 행공간 기저 `V`를 구합니다.

\[
d = g - V^\top Vg,\qquad\Delta\theta=\eta\frac{d}{\|d\|_2}.
\]

이상적인 실수 연산에서는 `A d≈0`입니다. 실제로는 dtype 반올림·비선형성·수치 오차가 있습니다. 따라서 제안을 임시 적용한 뒤 목표와 보존 예제의 실제 점수 변화, 보존 예제별 최대 절대 변화까지 계산합니다. 실행 가능한 방향이 없으면 실패 사유를 반환합니다.

기존 `optimize`는 이 작은 투영 제안과 실측값을 반환하는 경로입니다. 제안이 개선·보존 조건을 통과했다고 자동 승인하는 API가 아닙니다.

새 `optimize_guarded`는 **target/preserve만** 사용해 좌표와 방향을 선택하고, 실제 dtype으로 반올림된 L2 trust radius 안에서 backtracking합니다. target 이득과 모든 preserve 예제·그룹의 하락 한도를 실제로 검사합니다. 후보가 선택된 뒤에만 독립 holdout을 한 번 검사하며, 실패하면 추가 step을 찾지 않고 제안을 거부합니다. 거부한 제안의 `changes`는 비어 있고 웹의 적용 경로도 이를 거부합니다.

통과한 제안도 유한한 예제의 로그확률 조건을 만족했다는 뜻입니다. 실제 태스크 정확도는 별도 평가가 필요합니다. 같은 holdout을 반복해서 보며 설정을 조절하면 독립성이 사라집니다. `apply`는 측정 당시와 동일한 모델 세션·revision·원본값에서만 허용하고 한 번의 Undo 단위로 저장합니다.

이는 AlphaEdit, CrispEdit 등 특정 논문의 재현 구현이 아닙니다. 명시된 작은 제약 최적화를 구현한 것이며, 논문 성능을 주장하지 않습니다.

여러 저장 텐서 이름이 같은 실행 파라미터를 공유하는 경우, 하나만 편집한 파일과 공유 파라미터에 개입한 실행 결과가 달라질 수 있습니다. 런타임은 이런 중복 저장 alias가 있는 파라미터의 기울기 기반 개입을 거부합니다. 먼저 해당 모델의 공유 관계를 유지하면서 중복 저장을 해소해야 합니다.

## 6. 제한된 선형 회로 증명

`certify_frozen_head`는 내장 데모의 마지막 untied `head`에만 적용합니다. 현재 prompt 마지막 위치에서 관측한 활성화 벡터와 bias를 고정하고, 지정한 가중치 좌표가 독립적인 `±epsilon` 실수 구간 안에서 변할 때 엄격한 top-1이 유지되는지 검사합니다.

모든 경쟁 출력의 최악 pairwise margin을 정확한 이진 유리수(`Fraction`)로 계산합니다. 모든 하한이 엄격히 양수일 때만 `certified`이며, 0 또는 음수가 있으면 `unknown`입니다. 표시용 float 근사는 판정에 사용하지 않습니다. 공유 storage, 기존 hook, terminal output 조건이 맞지 않으면 거부합니다.

이는 **고정한 활성화 하나의 exact-real affine 명제**입니다. 실제 부동소수점 누적 오차, upstream 변화, 다른 prompt, 여러 토큰 생성, 일반 Transformers, 전체 능력 보존을 증명하지 않습니다. 단순한 forward 실측이나 guarded 편집의 표본 조건을 이 수학적 증명과 혼동하지 않습니다. 정확한 명제·수식·테스트 범위는 [편집 설계의 선형 회로 경계](editing.md#한정된-증명-고정-활성화-선형-회로-경계)에 있습니다.

## 7. 실험 기록과 상태 동일성

각 실험은 입력, 점수 정의, 결과, UTC 시각, 앱 버전, 모델 세션, revision, 원본 fingerprint, weight snapshot SHA-256을 남깁니다. snapshot은 원본 지문·revision·전체 sparse patch를 담습니다. 이 직렬화 내용이 같으면 같은 snapshot을 사용합니다. Undo로 가중치 값이 이전과 같아져도 revision이 달라졌다면 별도 snapshot이 생깁니다.

실험 JSON에 있는 `weight_snapshot_sha256`으로 `/api/snapshots/{id}`를 조회해 패치를 받을 수 있습니다. 같은 원본 체크포인트를 열고 패치를 적용하면 해당 실험의 가중치를 재구성할 수 있습니다. 실행 결과를 재현하려면 모델 설정·토크나이저도 같아야 하므로, `runtime_provenance`에는 추적하는 설정·토크나이저 파일의 SHA-256과 실행 dtype·장치를 기록합니다. 이 파일들이 외부에서 바뀌면 세션을 다시 열도록 요구합니다. 패키지 버전, 하드웨어, 부동소수점 커널 등도 영향을 줄 수 있으므로 GPU와 CPU 간 비트 단위 일치를 보장하지 않습니다.

첫 snapshot 생성 시 체크포인트 해시를 계산합니다. 이는 모델 크기에 비례하는 읽기 비용이 발생합니다. POSIX에서는 파일 stat identity가 유지되는 동안 캐시합니다. Windows의 `st_ctime`은 생성 시각일 수 있으므로, 캐시가 있는 패치 생성·검증에서는 내용 SHA-256을 다시 확인합니다. Windows의 체크포인트 export는 복사 전에 원본 지문을 준비·검증하고 게시 직전에도 다시 검증합니다. 일반 조회는 모든 플랫폼에서 저렴한 stat 확인을 사용하므로, mtime까지 복원한 외부 변경을 매 화면 조회에서 검출한다고 보장하지 않습니다. 원본을 다른 프로그램에서 동시에 수정하지 않아야 합니다. 변경이 감지되면 기존 세션으로 계속 실험하지 않습니다.

평가 보고서에는 데이터 지문, split, 생성·채점·bootstrap 설정과 라이브러리 버전도 포함됩니다. SAE artifact는 `sae/<id>/nwl_sae.json`과 `sae.safetensors`에 저장하며 모델/overlay/메타데이터 지문, revision, 레이어·shape·normalization, 학습 설정, 데이터 지문과 가중치 checksum을 검증합니다. 다른 revision에서 자동 재사용하지 않으며 학습 표본 중복을 독립 평가로 표시하지 않습니다. 파일 계약은 [해석 실험](interpretability.md#5-artifact-계약과-외부-사전)을 참고하세요.

## v0.3의 추가 실행 계약

`multiple_choice.py`는 선택지별 조건부 로그확률 합과 명시적인 문자/토큰 정규화를 계산합니다. 연결 토큰화 경계가 합쳐지거나 서로 다른 선택지가 동일 토큰으로 해석되는 입력은 거부합니다. 원본 비교는 실행 모델에만 임시 값을 복원하고 현재 overlay·revision·history를 보존합니다. `benchmarks.py`는 공식 ARC의 answer label을 실제 선택지 index로 매핑하고 고정 seed의 SHA 순서로 표본을 선택합니다. CLI는 Parquet/JSON 원본 파일 해시를 기록하며, Python importer가 받는 출처 선언 자체를 원격 원본 인증이라고 표현하지 않습니다.

`campaigns.py`는 계획의 canonical hash를 고정하고 target·preserve·step holdout·final audit의 정규화 문자열과 실제 토큰 중복을 검사합니다. 임시 sparse 개입을 중첩하여 승인된 단계만 이어가고 모든 단계의 이전 목표 점수를 남깁니다. 획득 시점과 이전 최고 점수에 대한 손실을 구분합니다. 마지막 후보의 최종 감사는 탐색 이후 한 번만 평가하며 결과를 보고 재탐색하지 않습니다. 예외·취소에도 임시 값과 requires_grad 상태를 복구합니다. 실제 적용은 승인된 net changes를 현재 revision에 한 번의 원자적 변경으로 저장합니다.

감사 재사용 표시는 같은 workspace의 유한한 저장 journal만 확인합니다. 실제 평가된 감사와 선언만 된 감사를 구분하고, 토큰 지문은 호환되는 모델·토크나이저 identity에서만 비교합니다. 정규화된 텍스트 중복은 별도로 비교합니다. 기록 밖 사용과 사전학습 오염은 확인하지 못합니다.

`sae_adapters.py`는 명시적 standard/ReLU F32 계약을 내부 encoder/decoder로 변환하고 원본 config·가중치 hash와 출처 선언을 보존합니다. `nwl-external-sae-v1`은 외부 학습 중복을 `null`로 표시합니다. width가 같다는 사실만으로 원래 hook과 동등하다고 표시하지 않습니다. SAE 파일의 atomic rename 이후 journal/report 쓰기가 실패하면 파일 저장 완료와 기록 미확인을 따로 반환하며 artifact id와 경로를 잃지 않습니다.

추가 job kind는 `multiple_choice`, `campaign`, `sae_import`입니다. 검증 endpoint는 `/api/datasets/validate-choices`와 `/api/campaigns/validate`입니다. 기존 직렬 큐·세션·revision·취소 계약을 공유합니다. 외부 SAE 소스 경로는 설정한 모델 디렉터리 안으로 제한하고 source config 다운로드를 지원합니다.

HF checkpoint 연결은 exact name 또는 `base_model_prefix`를 한 번 붙인 유일한 이름을 사용합니다. 모든 실행 parameter는 여전히 workspace의 실제 storage로 덮여야 합니다. 공식 GPT-2의 legacy F32 causal mask는 현재 구조의 bool 삼각 mask와 값까지 같을 때만 허용하며 수정된 mask는 거부합니다. 이 mask는 학습 parameter가 아니므로 source element 수와 executable parameter 수가 다를 수 있습니다. 원본 가중치 파일은 변경하지 않습니다.

## 참고한 1차 문서

- [SafeTensors 공식 문서](https://huggingface.co/docs/safetensors/index)
- [SafeTensors 형식 명세](https://github.com/huggingface/safetensors)
- [PyTorch autograd](https://docs.pytorch.org/docs/stable/autograd.html)
- [Transformers AutoModel과 local_files_only / trust_remote_code](https://huggingface.co/docs/transformers/model_doc/auto)

이 프로젝트의 구현 보장은 테스트와 코드 범위에 한정됩니다. 참고 문서가 프로젝트 전체의 해석 가능성이나 성능을 보증하는 것은 아닙니다.
