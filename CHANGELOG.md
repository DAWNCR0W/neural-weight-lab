# Changelog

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
