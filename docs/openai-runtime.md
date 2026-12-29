# Fit Core AI 운영 전환

## 기동 및 확인

운영 환경에서 BE 외부에 AI 포트를 직접 공개하지 않는다. `POST /api/ai/routine-feedback`과 `POST /api/ai/stt`도 BE의 `X-Fitcore-Internal-Token`을 검증한다. 이 두 경로에는 모델 비용 예약을 붙이지 않는다. 직접 호출하던 신뢰 서버는 토큰 헤더를 함께 전송해야 한다. 브라우저와 앱에는 내부 토큰을 배포하지 않는다.

이미지 빌드 중 `appuser`가 `python -m engines.food.catalog`와 `python -m engines.supplement.kb_documents`를 실행한다. 영양제 프로필, 상호작용, 안전 규칙의 지정 파일 셋 중 하나라도 없거나 비었거나 올바르게 읽히지 않으면 빌드가 실패한다. 배포 볼륨으로 `/app/data/curated` 또는 `/app/data/documents`를 가리지 않는다.

- Python 3.11 이미지와 requirements-slim.txt 조합은 루틴, 운동기록, 식단, 영양제 문서 검색을 지원한다. Whisper와 식품 벡터 검색은 별도 전체 런타임에서만 사용한다.
- 배포 환경에서 APP_ENV=production, LLM_PROVIDER=openai, DATABASE_URL, AI_CORS_ALLOWED_ORIGINS를 지정하고 OPENAI_API_KEY는 런타임 비밀 저장소에서 주입한다. 이미지, 로그, 명령줄, Git에 키를 쓰지 않는다.
- 프로젝트 루트에서 `uvicorn main:app --host 0.0.0.0 --port 8000` 또는 `./run_ai_server.ps1`로 기동한다. 예전 Gemini, Ollama 선택값과 ALLOW_LOCAL_LLM_IN_PRODUCTION은 운영에서 효력이 없다. 개발용 로컬 실험에만 별도 의존성과 명시적 LLM_PROVIDER=local을 사용한다.
- SUPPLEMENT_RAG_DB_PATH 기본값은 ./data/chroma_db이다. 운영에서는 이 경로와 같은 상위 디렉터리의 documents 안에서 저장소에 포함된 세 가지 JSON 파일을 읽는다. 경로를 바꾸면 같은 구조로 마운트한다. Chroma, GPU, 웹 검색, 질의 재작성 LLM이 필요 없다.
- `GET /api/ai/health`의 ai=up, llmProviderEffective=openai, llm=up, supplementRag=ready를 확인한다. llm은 키 설정 여부만 표시한다. 잘못된 키, 프로젝트 사용 한도, 외부 장애는 유료 요청 없이 이 검사로 판별할 수 없다. 키가 비어 있으면 down이 되고 규칙 기반 폴백이 동작한다.

## 운영 데이터와 오프라인 검증

- 식품별 제품 표시값과 기본값을 먼저 적용한다. 표준 음식·원재료는 Git에 포함된 `data/curated/food_standard.csv` 19,893행을 사용한다. 추가로 내려받거나 원본 파일을 마운트할 필요가 없다. 벡터 인덱스 없이도 이름으로 조회한다. 조리법이 다르거나 참고 자료가 충돌하는 경우 식품표가 실제 레시피를 대변하지 못할 수 있다.
- 배포 빌드 시 앱 사용자로 `python -m engines.food.catalog`를 실행한다. 누락 또는 SHA-256 불일치 시 이미지 생성이 실패한다. 기존의 넓은 데이터 볼륨을 /app/data에 마운트해 동봉 자료를 가리지 않는다. 컨테이너 시작 전 같은 명령으로 재확인할 수 있다. 식품표가 없는 구형 이미지에는 제품 기본값과 모델 추정만 남을 수 있으므로 별도 검증 없이 이 수치를 비교하지 않는다.
- 출처는 공공데이터포털의 [음식 표준데이터](https://www.data.go.kr/data/15100070/standard.do)와 [원재료성식품 표준데이터](https://www.data.go.kr/data/15100065/standard.do) 계열이다. 로컬 정제본의 출처와 기준일 열을 보존했다. 식약처 음식 자료 기준일은 2026-04-29, 농촌진흥청은 2025-12-23, 국립수산과학원은 2026-01-13이다. 일부 보정 행은 개별 출처를 확인한다. 재배포 시 [공공데이터 이용정책](https://www.data.go.kr/ugs/selectPortalPolicyView.do)과 원자료별 조건을 확인한다.
- 갱신할 때만 승인된 `data/food_db/food_db_clean.csv`에서 `python scripts/export_food_catalog.py`로 열을 선별한다. 원본이나 업체별 가공품 색인, 평가 정답은 포함하지 않는다. 갱신 전 출처·열·단위·영양값을 검토한 뒤 원본과 산출물 체크섬 및 표본 테스트를 함께 업데이트한다. 기본 모델 검증·평가에는 네트워크 연결이 필요 없다.
- 원본 질문이나 모델 응답은 공유 로그에 기록하지 않는다. 명시된 이름·연락처·식별자·인증 문자열은 요청 직전에 제거한다. 표식 없는 이름, 주소, 문자로 풀어 쓴 숫자까지 모두 식별할 수는 없다. 시스템 입력에는 외부 전송이 허용되는 최소 정보만 포함해야 한다.
- 응답 재생은 동일한 모델과 전송 본문에 대해서만 유효하다. 근거 문서나 요청이 바뀌면 기존 응답을 재사용하지 않는다. 실제 요금, 호출 권한 및 실시간 모델 품질은 오프라인 재생으로 확인할 수 없다.

## 루틴 운동 카탈로그 파일

유료 준비 상태(`GET /internal/ai/paid-readiness`)에 ROUTINE이 나오려면 검증된 운동 카탈로그 파일이 필요하다. 다른 세 기능은 이 파일과 무관하다.

- 네트워크와 DB 없이 `python scripts/build_exercise_catalog.py <새 파일>`로 만든다. 원본은 `scripts/exercise_tier.xlsx`다. 기존 파일은 덮어쓰지 않으며, 출력된 두 설정값을 그대로 쓴다. `scripts/`는 이미지에 없으므로 배포 전에 만들어 읽기 전용으로 마운트한다.
- `FITCORE_AI_EXERCISE_CATALOG_PATH`는 절대 경로, `FITCORE_AI_EXERCISE_CATALOG_SHA256`은 파일 전체의 SHA-256이다. 요청과 준비 상태 확인 때마다 체크섬, 174행, 필수 열과 값을 다시 검사한다.
- 둘 중 하나라도 설정되어 있으면 파일만 사용한다. 파일이 없거나 비었거나 손상되었거나 체크섬이 다르면 ROUTINE이 준비 상태에서 빠지고, 루틴 요청은 송신 기록과 모델 호출 없이 500으로 끝난다. SQL 테이블로 넘어가지 않는다. 사유는 `[exercise catalog] routine closed:` 로그에 경로 없이 남는다.
- 둘 다 없으면 기존처럼 DATABASE_URL에서 `exercise_tier`, `user_profiles`, `workout_sessions`, `workout_sets`를 읽고, 프로필이나 기록 조회에 실패하면 루틴을 만들지 않는다. 준비 상태에는 ROUTINE이 나오지 않는다.
- 파일을 쓰면 루틴 생성은 사용자 데이터를 SQL에서 읽지 않는다. DATABASE_URL에 `exercise_tier`, `user_profiles`, `workout_sessions`, `workout_sets`, `routine_feedback`이 없어도 된다. 프로필과 최근 기록은 BE가 요청마다 `routineContext`로 보낸다. 비용 예약 확인은 별개다. `FITCORE_AI_CLAIM_URL`이 없으면 DATABASE_URL의 원장을 쓰며, 이때는 준비 상태에 아무 기능도 나오지 않는다.
- 의견은 계속 `POST /api/ai/routine-feedback`으로 DATABASE_URL의 `routine_feedback`에 저장한다. 파일을 쓰는 루틴은 이를 읽지 않으므로 의견 기반 순위를 쓸 수 없다. `ENABLE_FEEDBACK_AWARE_RANKING=true`여도 경고 로그만 남기고 의견 없이 순위를 정한다.

### BE가 보내는 routineContext

`POST /api/ai/generate-routine` 본문 최상위의 객체다. 파일을 쓸 때만 필수이고, 파일을 쓰지 않으면 무시한다.

```json
{"userId": "user-1", "timeAvailableMin": 45, "routineContext": {
  "version": 1, "actorId": "user-1",
  "profile": {"goal_type": "strength", "split_type": "PPL", "split_label": "push", "experience_level": "intermediate",
    "strength_baseline": [{"exerciseId": "30", "exerciseNameSnapshot": "바벨 벤치프레스", "workingWeightKg": 100, "reps": 5}],
    "equipment_access": ["BARBELL"], "pain_areas": [{"body_part": "knees", "side": "left", "severity": "mild"}]},
  "recentSets": [{"exercise_id": "30", "exercise_name": "바벨 벤치프레스", "primary_muscle": "chest", "weight_kg": 82.5,
    "reps": 8, "rir": 2, "rpe": null, "is_failure": false, "equipment_type": "BARBELL", "movement_type": "COMPOUND"}]}}
```

- 바깥 키 네 개는 모두 필수이고 다른 키는 거부한다. `version`은 정수 1, `actorId`는 최상위 `userId`와 같은 문자열이다. 프로필이 없으면 `profile`을 null로, 기록이 없으면 `recentSets`를 빈 배열로 명시한다. `recentSets`는 최대 90개다.
- `profile`과 `recentSets` 안의 키는 `engines/schemas.py`의 `UserProfileContext`, `RecentSetRecord`와 같은 snake_case만 허용한다. `strength_baseline`만 저장된 JSON을 그대로 보내면 AI가 SQL 조회 때와 같은 방식으로 정규화한다. 문자열은 255자까지이고 중괄호, 줄바꿈, 제어 문자가 있으면 거부한다. 숫자는 문자열로 보내지 않으며 `reps`는 정수다.
- 최근 기록은 BE가 기존 SQL 조회와 같게 고른다. 최근 3회 세션의 working 세트를 최신순으로 보낸다. AI는 이 범위와 순서를 확인하지 않고, `primary_muscle`, `equipment_type`, `movement_type`을 파일에서 채우지도 않는다.
- 저장된 부상 부위가 있으면 `pain_areas`를 반드시 보낸다. 빠지면 부상이 없는 것으로 처리한다.
- BE는 자신이 인증한 사용자의 저장 데이터로 이 객체를 만든다. 앱이나 브라우저가 보낸 `routineContext`는 버린다. AI는 내부 토큰과 예약 헤더가 확인되지 않으면 403으로 거부한다.
- 객체가 없거나 형식이 다르면 송신 기록과 모델 호출 없이 422(`Invalid routine context`)로 끝나고 SQL로 대신 채우지 않는다. 개인 데이터이므로 AI는 요청 처리 중에만 사용하고 로그, 파일, 응답에 남기지 않는다. BE와 프록시도 본문을 기록하지 않는다.
- 준비 상태는 BE가 이 객체를 보내는지 알 수 없다. BE를 먼저 배포한 뒤 파일 설정을 켠다. 순서가 바뀌면 ROUTINE이 준비된 것으로 나오는데도 모든 루틴 요청이 422가 된다.

### 파일의 한계

- 스프레드시트에는 `substitute_exercise_ids`가 없어 파일의 해당 열은 비어 있다. 운영 DB에 대체 운동 매핑이 있다면 파일을 쓰는 동안 그 가산점과 추가 후보는 적용되지 않는다. 통증과 장비 필터는 그대로다.

## 요청 한도

각 행의 접두사 뒤에 _MODEL, _MAX_TOKENS, _TIMEOUT_SECONDS를 붙인다. 토큰은 응답 상한이고 시간은 HTTP 읽기 제한이다.

| 접두사 | 기본 모델 | 최대 출력 토큰 | 읽기 초 | 메시지 합계 문자 상한 |
|---|---|---:|---:|---:|
| OPENAI_ROUTINE | gpt-5.4-mini | 4096 | 28 | 32000 |
| OPENAI_NLP | gpt-5.4-nano | 1536 | 12 | 8000 |
| OPENAI_DIET | gpt-5.4 | 2048 | 18 | 12000 |
| OPENAI_SUPPLEMENT | gpt-5.4-mini | 1536 | 18 | 32000 |

- GPT-5.4 세 모델과 날짜가 붙은 스냅샷만 허용한다. 출력 토큰 1~8192, 읽기 제한 1~60초 범위를 벗어나거나 파싱에 실패하면 기본값을 적용한다. 연결 제한은 최대 4초다. 네트워크 단계별 제한이므로 역방향 프록시와 백엔드의 전체 타임아웃에 여유를 둔다.
- 요청별 최대 1회, 자동 재시도와 다른 모델로 전환은 없다. API는 [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)로 고정하고 reasoning_effort=none과 store=false를 지정한다. 아래의 코치 도구 선택만 Responses API를 쓴다. 루틴과 두 기록 추출에는 [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)를 쓴다.
- 계정 비용의 총액 차단은 별도 운영 통제 대상이다. 실제 트래픽을 열기 전에 호출 권한, 호출 빈도 제한, 프로젝트별 청구 설정을 확인한다. 실키 테스트는 QA가 합성 입력과 별도 예산 내에서만 진행한다.
- API 서버는 내부망에서만 접근하도록 제한하고 인증·접근 제한은 백엔드를 통한다. LANGSMITH_TRACING, LANGCHAIN_TRACING_V2 등 원문 추적을 끄고 프록시에서 본문과 인증 헤더를 저장하지 않는다. 모델로 전송되는 기록과 질문에서 흔한 이메일, 전화번호, 식별번호 등을 가리지만 자유 문장의 완전한 익명화는 보장하지 않는다.

## 장애 처리와 복구

- 루틴은 안전한 후보에 한정해 규칙 기반 처방을 반환한다. 응답 거절·길이 초과·파싱 실패는 schemaError, 타임아웃은 llmTimeout, 인증·429·기타 연결 실패는 networkError로 분류한다. 적합한 운동이 없으면 failed/emptyCandidate를 반환한다.
- 운동·식단 로그는 결정론적 분석을 시도한다. 영양제에서 근거가 없거나 무관하면 모델을 호출하지 않고 출처 없는 보류 응답을 준다. 생성 장애 시에는 관련 문서만 활용한다.
- 장애 시 키 주입을 해제하고 프로세스를 재시작하면 네트워크 호출 없이 폴백을 확인할 수 있다. 모델·한도 설정만 바꿨다면 검증된 환경 설정으로 복원한다. 코드 롤백 시 운영 담당이 직전 검증된 이미지와 해당 버전의 설정을 함께 복원한다. 유료 호출을 다시 열려면 아래 V20~V23 검증과 서버 양쪽의 설정이 모두 필요하다.


## 유료 AI 접근과 금액 예약

- 기본 상태에서 유료 모델 호출은 닫혀 있다. 검증에는 합성 자료와 가짜 자격 증명을 사용한다. 승인 및 비용 보호가 해제되면 유료 경로를 닫고 직접 기록 기능은 유지한다.
- 서버 사이에서만 무작위 ASCII 32~256자의 `FITCORE_AI_INTERNAL_TOKEN`을 비밀 저장소로 배포한다. 브라우저·앱·URL·로그·빌드 인자에는 넣지 않는다. 프록시에서 외부가 보낸 `X-Fitcore-*` 헤더를 버리고 내부망 TLS와 방화벽을 적용한다. 운영 또는 API 키가 있는 환경에서 잘못된 인증은 본문 처리 전에 403이다. 인증되지 않은 직접 OpenAI 어댑터 호출도 거부한다.
- BE의 승인, 정원, KST 일일 한도와 금액 원장 V20~V22, V23의 중복 청구 방지 테이블을 함께 배포한다. AI의 DATABASE_URL은 같은 원장을 가리켜야 한다. 기존 권한에 추가로 ai_budget_lock 행 잠금 및 SELECT, ai_budget_cycles 및 ai_budget_reservations SELECT, ai_dispatch_claims SELECT/INSERT가 필요하다. AI가 테이블을 생성하지 않는다. DB와 두 서버는 UTC를 동기화한다. 일부 버전만 돌아가면 유료 요청은 허용하지 않는다.
- 실제 지급 주기와 잔액·미정산·기존 외부 사용분·QA 전액·예비액 및 모델별 최신 단가와 자동 유료 전환 차단을 확인하기 전에는 양쪽 모두 비활성 상태를 유지한다. 검증 완료 후에만 BE의 fit.trainer.cost.enabled와 AI의 FITCORE_AI_PAID_ENABLED를 활성화한다. 계정의 실시간 과금 차단 여부는 서버 코드만으로 입증할 수 없다. 로컬 음성 인식은 내부 인증과 BE 횟수 제한을 거친다.
- BE는 모델 요청 직전 X-Fitcore-Internal-Token, X-Fitcore-Reservation-Id(서버 UUID v4), X-Fitcore-Model, X-Fitcore-Max-Input, X-Fitcore-Max-Output을 보낸다. AI는 인증 후 기능별 모델을 확인하고 메시지·스키마 포함 JSON UTF-8 길이에 프레이밍 여유 2,048을 더해 입력 상한과 비교한다. 이는 보수적 사전 추정이다. 공급자 내부 토큰 수와의 완전한 일치나 최대 청구액은 보장하지 않는다. 기본 예약 입력 상한은 ROUTINE 98,304, WORKOUT 32,768, DIET 49,152, SUPPLEMENT 98,304다. 출력 상한은 양쪽을 동일하게 맞춘다.
- DB에 유효한 MEMBER/HELD 예약이 있으며 발급 후 60초 이내, 주기·모델·기능·상한·양수 단가·금액이 일치하는 경우에만 예약 ID를 고유키로 한 번 기록하고 외부로 전송한다. 독립 트랜잭션으로 기록하므로 재시작해도 같은 예약으로 재전송할 수 없다. 모델 요청에 내부 토큰, 예약 ID, 사용자 ID를 넣지 않는다.
- 응답의 X-Fitcore-Reservation-Id와 X-Fitcore-Usage를 대조한다. SETTLED일 때만 X-Fitcore-Input-Tokens, X-Fitcore-Output-Tokens로 보수적 비용을 정산한다. UNUSED는 외부 요청을 시도하지 않았으며 기존 송신 기록도 없는 정상 응답에만 사용한다. UNKNOWN, 응답 유실, DB 오류, 중복·불일치 등은 예약 보류를 유지하고 재전송을 금지한다. 가격·캐시 할인과 실제 청구액 차이는 운영자가 별도 확인한다.

- 관리자 경고는 지급액의 70%부터 표시한다. 예약 예상액까지 합산하여 85%에 이르는 루틴·식단·영양제 요청과 95%에 이르는 모든 요청을 차단한다. 별도 풀 한도와 일일 한도는 이 비율보다 먼저 적용한다. 사용량이 불명확하거나 계정의 표준 요금 적용 및 자동 추가 과금 차단을 확인하지 못했으면 활성화하지 않는다.
- 장애 복구 시 V22 예약과 V23 송신 기록을 동일한 시점으로 복구한다. 한쪽만 되돌리면 이미 전송한 요청이 미전송 상태처럼 보일 수 있다. 불일치 시 자동 재전송하지 말고 비활성 상태로 두고 원장을 대조한다.


## 코치 도구 선택

`POST /api/ai/coach-plan`은 BE가 보낸 고정 단어 목록만 받아 모델이 도구 이름을 최대 하나 고르게 한다. 질문 원문, 이름, ID, 날짜, 기록은 받지 않으며 다른 필드나 값이 있으면 송신 기록과 모델 호출 없이 4xx로 거부한다. BE가 예약 전에 확인할 호환 표시와 상태별 응답은 루트의 `CAPABILITY.md`에 있다. 같은 경로의 버전 2는 `engines/coach_terms.txt`에 있는 낱말만 받아 기간이 붙은 호출을 최대 세 개 고른다. 예약, 정산, 재전송 금지 규칙은 같다.

- WORKOUT 예약을 쓰므로 모델은 `OPENAI_NLP_MODEL`을 따른다. 별도 환경 변수는 없다. 출력은 예약 상한과 128토큰 중 작은 값이고, 송신 기록을 포함한 전체 제한은 9초다.
- `FITCORE_AI_PAID_ENABLED`나 키가 없으면 403이 아니라 빈 선택과 `UNUSED`를 200으로 답한다. 이 상태에서도 토큰과 예약 헤더는 모두 확인한다. 송신 기록 후 실패하면 빈 선택과 `UNKNOWN`이며 다시 보내지 않는다.

## 영양제 근거와 비용 정산

제품과 성분이 확인되지 않거나 요청한 주제를 뒷받침하는 문서가 없으면 근거 부족으로 안내하고 모델에 전송하지 않는다. 약물·식품·질환 사이의 관계만 질문한 경우에도 모델을 호출하지 않는다. 이때 정확히 대응하는 검수 규칙이 있으면 근거와 상담 안내를 포함해 `mode=full`로 답하고, 없으면 `mode=degraded`로 답한다. 답변은 서버가 검증한 문서에서 구성하며, 출처와 상담 안내를 함께 표시한다.

기본 설정인 `SUPPLEMENT_DOCUMENTS_ONLY=false`에서는 근거가 있는 영양제 질문에 대해 `OPENAI_SUPPLEMENT_MODEL`에 문서 ID의 표시 순서만 요청한다. 모델이 만든 문장은 표시하지 않는다. 모델이 문서를 누락해도 검증된 근거와 경고는 유지한다. 응답 형식이 맞지 않거나 호출에 실패하면 서버가 정한 순서를 사용한다. 요청 본문이 바뀌어 이전 자유 생성 요청의 캐시를 그대로 비교할 수 없다.

질문과 문서를 외부로 보내지 않으려면 AI 프로세스에 `SUPPLEMENT_DOCUMENTS_ONLY=true`를 설정하고 재시작한다. 대소문자와 양쪽 공백을 제외하고 true일 때만 적용된다. 이 경우 영양제 경로는 검수한 JSON 문서만 읽으며 모델과 Chroma를 초기화하지 않는다. 문서가 없거나 잘못되면 근거 제공을 보류한다. 다른 세 기능과 공통 상태 확인의 `llm` 값은 그대로다. 이 옵션은 BE의 접근 제한이나 사전 예약을 해제하지 않는다. 예약된 요청에서 모델을 호출하지 않으면 V23 송신 기록이 없고 정산 상태는 `UNUSED`다.

`mode`는 근거 기반 응답의 제공 여부를 나타낸다. 비용은 실제 송신 여부와 내부 예약 상태를 기준으로 처리한다. 미송신 응답은 `full`도 `UNUSED`로 정산할 수 있다. 기존 재생 검사기는 이 경우를 `unexpected_withheld`로 분류할 수 있으므로 응답의 근거, 송신키 수와 정산 상태를 함께 대조한다.
