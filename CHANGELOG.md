# Changelog

## 0.3.0 — 2026-12-08

고정된 공개 평가 데이터, 누적 편집의 간섭 측정, 명시적 외부 SAE 변환을 연결했습니다. 재현 가능한 실제 모델의 중립·부정적 결과도 함께 공개합니다.

### Added

- 조건부 객관식 평가: 선택지 로그확률 합·문자·토큰 정규화, 정답률·gold margin·wins/losses·최악 변화·paired bootstrap, 원본 대 현재 누적 overlay 비교.
- 공식 revision의 ARC-Easy/Challenge importer: label 매핑, SHA 기반 결정적 subset, 실제 원본 파일 해시, 출처·라이선스·전처리 기록. JSON과 선택적 Parquet 입력.
- 고정된 최대 8단계 편집 캠페인: 단계별 gate, 이전 목표 행렬, 획득 시점 대비 손실, 누적 보존, 최종 후보의 한 번의 감사, 원자적 제안 적용.
- 명시적 SAELens standard/ReLU F32 변환: input centering·bias 수식, SafeTensors shape/dtype/유한성, 원본 config와 파일 해시, 실제 activation 폭 검사, 모델·revision 연결.
- 외부 SAE의 학습 중복을 `null`로 표시하고 재구성·행동 치환·잔차 보존 특징 개입을 별도로 측정.
- 한국어 연구 UI의 객관식·누적 편집·외부 SAE 화면, 7개 파일 기반 CLI 명령과 입력 validator.
- 고정 SmolLM2/ARC 및 GPT-2/공개 SAE의 재현 스크립트, aggregate JSON, 비용·원본 복구·프로토콜 한계 문서.
- 배포본에 새 예제·실측 증거·재현 코드를 포함하고 wheel과 sdist의 코드·메타데이터·필수 재현 파일을 검증.

### Fixed

- 과학 선택지의 대소문자 의미 보존: `Rr`/`rr`, `mW`/`MW`를 잘못 합치지 않고 exact-string 및 실제 token alias만 거부.
- 공식 GPT-2의 base-model 이름을 실행 모델에 명확히 연결. legacy F32 causal mask가 구조와 정확히 일치하는지 검증하고 수정된 파생 mask의 실행은 거부.
- 가중치 개입은 실제 checkpoint에 저장된 이름을 요구하여 실행 객체의 alias가 자원 검사와 dtype 계약을 우회하지 않도록 수정.
- SAE 저장 후 journal/report 작성 실패를 저장 실패로 잘못 표시하지 않음. 저장된 artifact id·경로와 기록 미확인 상태를 유지하고 UI에 표시.
- SAE 목록 갱신 실패가 이미 완료한 작업의 결과·다운로드를 숨기지 않도록 수정.
- 감사의 선언만 된 중복과 실제 평가된 중복을 구분. token hash 비교는 호환되는 모델/토크나이저 metadata에서만 수행하고 텍스트 중복은 별도 표시.
- 재현 스크립트의 입력 캐시를 정확한 파일 allowlist로 제한하고 source symlink·추가 checkpoint index/shard·입력 디렉터리 내부 결과 출력을 거부. 측정 전후 구현 파일 hash 확인.

### Measured scope

고정 ARC 64문항에서 승인된 4개 BF16 좌표 편집 후 sum 정답률은 **32/64 → 32/64**였고, char/token 정답률도 그대로였습니다. 두 단계 중 첫 단계는 holdout에서 거부됐으며, 두 번째 단계만 승인됐습니다. 일부 로그확률 하락도 기록했습니다.

공개 GPT-2와 24,576-feature SAE에서 독립 원본 수식 대비 최대 오차는 약 **1.19e-7**이었습니다. 미리 정한 feature 0은 네 입력에서 모두 비활성이어서 제거 효과도 0이었습니다. 원래 TransformerLens hook·BOS·전처리와의 동등성 및 외부 학습 중복은 검증되지 않았습니다.

이 결과는 일반 지능 향상, 모든 능력의 보존, 모든 가중치의 의미 해독을 뜻하지 않습니다. [v0.3 검증 기록](docs/validation-v0.3.md)과 두 공개 모델 실측 문서에 실행 조건과 남은 범위를 명시했습니다.

## 0.2.0 — 2026-12-07

실제 평가와 인과적 실험을 연결한 연구 확장입니다. v0.1의 파일 편집/API는 유지합니다.

### Added

- 명시적 edit/validation/holdout JSON·JSONL, 중복 프롬프트·ID 검사, 데이터 지문.
- 원본 체크포인트와 누적 편집의 greedy exact match, normalized match, token F1, 목표 로그확률 비교.
- 예제·그룹별 변화, 회귀 개수, 최악 변화, seed 고정 paired bootstrap 구간, 학습 중복 경고.
- 선택적 실제 `lm-eval` adapter: likelihood, rolling likelihood, greedy generation; cache/revision 분리.
- Prompt-only activation patching, 명시적 토큰 대응, 정의되지 않은 회복률 처리.
- Discovery/holdout 대조 프로파일과 feature별 실제 제거 실험.
- 작은 ReLU SAE의 학습·독립 재구성/행동 측정·안전한 artifact 로드·잔차 보존 feature 개입.
- 최대 4,096개 좌표의 forward-only 방향 차분과 곡률, dtype 반올림으로 방향이 무효화되면 예측 생략.
- Trust radius, backtracking, 예제별·그룹별 보존 한도, 후보 선택 후 한 번의 holdout 검사를 포함한 guarded edit.
- 내장 데모의 고정 activation·마지막 affine 층에 한정한 정확한 유리수 box 경계.
- 자원 계획값, 선택적 메모리 예산, 실패한 모델 로드/동기화 복구.
- 직렬 작업 대기열·진행 상태·협력적 취소와 새로운 한국어 연구 화면.
- `nwl validate-dataset`, `nwl evaluate` CLI 및 정확한 패치를 포함한 보고서.
- Linux/Windows CI, 별도 optional harness CI, wheel/sdist build artifacts.
- 동일 CI 실행에서 검증한 배포 파일·체크섬을 main 검증 후 GitHub release로 자동 게시.

### Fixed

- 장기 작업 중 모델 변경을 바로 거부하고 조회 요청이 worker를 점유하지 않도록 변경.
- 작업 상태/취소와 최소 세션 endpoint를 모델 lock과 독립적으로 제공해 새로고침 후에도 취소 가능.
- 실험 기록은 모델 계산 중에도 조회·내보내기 가능.
- 작업 목록과 busy 상태를 같은 snapshot으로 계산해 완료 직전 polling 중단 방지.
- 편집안 적용·메타데이터 조회에 UI action guard를 공유해 중복 클릭 충돌 방지.
- 거부된 편집안 적용 차단, 적용 자체의 실험 이력 기록. 편집 후 기록 저장 실패 시 적용된 revision과 경고를 명시.
- 일시적인 상태 조회 실패에 제한된 재시도, 가장 최근 SAE artifact부터 표시.
- 실제 prompt token ID로 SAE·대조 프로파일의 중복과 holdout 오염 검사. SAE manifest v2는 토큰 지문을 요구.
- 선택한 gradient만 CPU에서 float64 투영하고, 평균 overflow·NaN·Infinity 증거로 편집이 승인되지 않도록 검사.
- Canonical 데이터 재파싱, CLI·UI의 2 MiB 제한 일치, 입력 오류 메시지와 HF tokenizer/runtime 버전 기록.
- 내부 workspace 경로의 symbolic link 거부.
- SAE와 평가 결과의 학습 중복·미검증 의미·조건부 증명 범위를 화면에 표시.

### Scope

측정한 표본의 개선, SAE reconstruction, 국소 미분, affine 회로의 조건부 증명은 각각 다른 결과입니다. 자동 의미 해독, 범용 신경망 정형 검증, 임의 수정의 완벽 예측, 모든 능력의 비손상 향상은 달성했다고 주장하지 않습니다. GGUF/packed quantization, 외부 SAE 포맷 일반 변환, 생성 코드의 격리 실행, GPU/대형 모델 성능 실측은 별도 검증이 필요합니다.

## 0.1.0 — 2026-12-07

- SafeTensors 조회·가역적 편집·원본 검증·패치·내보내기.
- 실제 민감도·평가·후보·ablation·SVD·활성화·조건부 방향 제안.
- 로컬 데모와 Transformers causal LM 실행, 실험별 정확한 snapshot.
- 최초 공개 구현. 이 버전의 별도 GitHub release tag는 생성하지 않았습니다.
