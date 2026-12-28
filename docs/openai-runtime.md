# Fit Core AI 운영 전환

## 기동 및 확인

- Python 3.11 이미지와 requirements-slim.txt 조합은 루틴, 운동기록, 식단, 영양제 문서 검색을 지원한다. Whisper와 식품 벡터 검색은 별도 전체 런타임에서만 사용한다.
- 배포 환경에서 APP_ENV=production, LLM_PROVIDER=openai, DATABASE_URL, AI_CORS_ALLOWED_ORIGINS를 지정하고 OPENAI_API_KEY는 런타임 비밀 저장소에서 주입한다. 이미지, 로그, 명령줄, Git에 키를 쓰지 않는다.
- 프로젝트 루트에서 `uvicorn main:app --host 0.0.0.0 --port 8000` 또는 `./run_ai_server.ps1`로 기동한다. 예전 Gemini, Ollama 선택값과 ALLOW_LOCAL_LLM_IN_PRODUCTION은 운영에서 효력이 없다. 개발용 로컬 실험에만 별도 의존성과 명시적 LLM_PROVIDER=local을 사용한다.
- SUPPLEMENT_RAG_DB_PATH 기본값은 ./data/chroma_db이다. 운영에서는 이 경로와 같은 상위 디렉터리의 documents 안에서 저장소에 포함된 세 가지 JSON 파일을 읽는다. 경로를 바꾸면 같은 구조로 마운트한다. Chroma, GPU, 웹 검색, 질의 재작성 LLM이 필요 없다.
- `GET /api/ai/health`의 ai=up, llmProviderEffective=openai, llm=up, supplementRag=ready를 확인한다. llm은 키 설정 여부만 표시한다. 잘못된 키, 프로젝트 사용 한도, 외부 장애는 유료 요청 없이 이 검사로 판별할 수 없다. 키가 비어 있으면 down이 되고 규칙 기반 폴백이 동작한다.

## 요청 한도

각 행의 접두사 뒤에 _MODEL, _MAX_TOKENS, _TIMEOUT_SECONDS를 붙인다. 토큰은 응답 상한이고 시간은 HTTP 읽기 제한이다.

| 접두사 | 기본 모델 | 최대 출력 토큰 | 읽기 초 | 메시지 합계 문자 상한 |
|---|---|---:|---:|---:|
| OPENAI_ROUTINE | gpt-5.4-mini | 4096 | 28 | 32000 |
| OPENAI_NLP | gpt-5.4-nano | 1536 | 12 | 8000 |
| OPENAI_DIET | gpt-5.4 | 2048 | 18 | 12000 |
| OPENAI_SUPPLEMENT | gpt-5.4-mini | 1536 | 18 | 32000 |

- GPT-5.4 세 모델과 날짜가 붙은 스냅샷만 허용한다. 출력 토큰 1~8192, 읽기 제한 1~60초 범위를 벗어나거나 파싱에 실패하면 기본값을 적용한다. 연결 제한은 최대 4초다. 네트워크 단계별 제한이므로 역방향 프록시와 백엔드의 전체 타임아웃에 여유를 둔다.
- 요청별 최대 1회, 자동 재시도와 다른 모델로 전환은 없다. API는 [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)로 고정하고 reasoning_effort=none과 store=false를 지정한다. 루틴과 두 기록 추출에는 [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)를 쓴다.
- 계정 비용의 총액 차단은 별도 운영 통제 대상이다. 실제 트래픽을 열기 전에 호출 권한, 호출 빈도 제한, 프로젝트별 청구 설정을 확인한다. 실키 테스트는 QA가 합성 입력과 별도 예산 내에서만 진행한다.
- API 서버는 내부망에서만 접근하도록 제한하고 인증·접근 제한은 백엔드를 통한다. LANGSMITH_TRACING, LANGCHAIN_TRACING_V2 등 원문 추적을 끄고 프록시에서 본문과 인증 헤더를 저장하지 않는다. 모델로 전송되는 기록과 질문에서 흔한 이메일, 전화번호, 식별번호 등을 가리지만 자유 문장의 완전한 익명화는 보장하지 않는다.

## 장애 처리와 복구

- 루틴은 안전한 후보에 한정해 규칙 기반 처방을 반환한다. 응답 거절·길이 초과·파싱 실패는 schemaError, 타임아웃은 llmTimeout, 인증·429·기타 연결 실패는 networkError로 분류한다. 적합한 운동이 없으면 failed/emptyCandidate를 반환한다.
- 운동·식단 로그는 결정론적 분석을 시도한다. 영양제에서 근거가 없거나 무관하면 모델을 호출하지 않고 출처 없는 보류 응답을 준다. 생성 장애 시에는 관련 문서만 활용한다.
- 장애 시 키 주입을 해제하고 프로세스를 재시작하면 네트워크 호출 없이 폴백을 확인할 수 있다. 모델·한도 설정만 바꿨다면 검증된 환경 설정으로 복원한다. 코드 롤백 시 운영 담당이 직전 검증된 이미지와 해당 버전의 설정을 함께 복원한다. 이 전환에는 AI 데이터베이스 마이그레이션이 없다.
