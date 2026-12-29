# Coach planner capability

How the backend finds out, before it reserves money, that this AI host serves `POST /api/ai/coach-plan` version 1.

## The compatibility field

It is one **response header** on the existing private readiness request:

```
GET {AI_BASE_URL}/internal/ai/paid-readiness
X-Fitcore-Internal-Token: <FITCORE_AI_INTERNAL_TOKEN>
```

```
HTTP/1.1 200
Content-Type: application/json
Cache-Control: no-store
X-Fitcore-Coach-Plan: 1

{"paidReady": true, "readyFeatures": ["ROUTINE", "DIET", "WORKOUT", "SUPPLEMENT"]}
```

| `X-Fitcore-Coach-Plan` | Meaning for the backend |
|---|---|
| present exactly once, value exactly `1` | The route exists, speaks contract version 1 and is configured to call a model now. |
| absent, repeated or any other value | Do not reserve and do not call. Use the answer without AI selection. |

- The standard JSON body is unchanged, so a backend that reads it strictly keeps working. An older AI host never sends the header.
- The header is sent only while `WORKOUT` is in `readyFeatures`, because the planner spends a `WORKOUT` reservation.
- Like the rest of readiness it reads configuration only. It does not prove that the provider accepts the key or that the
  claim service answers, and it authorizes nothing: each call still needs its own reservation and claim.

Callers requesting the planner specifically send a single `X-Fitcore-Coach-Plan: 1` request header. Only for that request when ready, the host also returns `coachPlanVersion` as the integer 1 in the JSON body. Older hosts cannot confirm this version. The backend must not reserve or dispatch unless both WORKOUT and the version are present.

## What to reserve

| Header | Value |
|---|---|
| `X-Fitcore-Model` | The model of the `WORKOUT` plan, `gpt-5.4-nano`. Any other model is refused with 403. |
| `X-Fitcore-Max-Input` | At least `8192`. The largest valid request needs less. The usual `WORKOUT` value 32768 is fine. |
| `X-Fitcore-Max-Output` | `16` to `8192`. The host never asks for more than `min(value, 128)` tokens. |
| `X-Fitcore-Reservation-Id` | Lowercase UUID version 4, used once. |

## Answers

| Situation | Status | `X-Fitcore-Usage` | `toolCalls` |
|---|---|---|---|
| The model chose one candidate | 200 | `SETTLED` | that one call |
| The model chose nothing, or its answer breaks the contract | 200 | `SETTLED` | `[]` |
| Paid calls off, no provider key, or caps too small for a call | 200 | `UNUSED` | `[]` |
| Claim denied, timeout, provider error or unusable usage data | 200 | `UNKNOWN` | `[]` |
| Token or reservation headers missing or wrong | 403 | none | none |
| Body not `application/json` / over 2048 bytes / any other shape | 415 / 413 / 422 | any | none |

`UNUSED` is sent only after the claim service confirms that nothing was claimed. Otherwise it becomes `UNKNOWN`.
A tool is returned only with `SETTLED`. Only status 200 with `UNUSED` releases the money. Never resend a reservation.

## Version 2

The same route also takes the words of the question and plans up to three calls with a period. Version 1 is unchanged.

The host offers it with a second response header on the readiness request above, `X-Fitcore-Coach-Plan-V2: 1`. It is sent
whenever the version 1 header is, provided that `engines/coach_terms.txt` was readable at start. The JSON body never
mentions version 2. Without exactly that header and value, do not send a version 2 body.

```
{"version": 2, "terms": ["다음주", "월요일", "일정"], "selected": true, "topic": "UNKNOWN", "period": "TODAY"}
{"version": 2, "toolCalls": [{"name": "AGENDA", "arguments": {"period": "NEXT_WEEK_MON"}}]}
```

| Request key | Value. No other key is accepted, and all five are required. |
|---|---|
| `version` | The integer 2. |
| `terms` | 1 to 80 words in question order, each exactly a line of `engines/coach_terms.txt`. Repeats are allowed. |
| `selected` | `true` or `false`: whether one member is selected. |
| `topic` | The tool of the previous question, any name below. `UNKNOWN` if there is none. |
| `period` | The period of the previous question, any value below except `DEFAULT`. `TODAY` if there is none. |

- Names: `GUIDE`, `UNKNOWN`, `PT_BALANCE`, `PT_UNSCHEDULED`, `INACTIVE`, `AGENDA`, `ATTENDANCE`, `WORKOUT_DATES`,
  `BENCH_TREND`, `PLATEAU`, `CALORIE_DEFICIT`, `PROTEIN_GOAL`, `BODY_TREND`, `LOW_ATTENDANCE`, `ROSTER_PLATEAU`.
- Periods: `DEFAULT`, `TODAY`, `THIS_WEEK`, `NEXT_WEEK`, `THIS_MONTH`, `LAST_MONTH`, `LAST_14_DAYS`, `LAST_3_MONTHS`,
  `THIS_WEEK_MON` to `THIS_WEEK_SUN`, `NEXT_WEEK_MON` to `NEXT_WEEK_SUN`. `DEFAULT` means that none was named.
- A plan has one to three calls that differ in name or period. `UNKNOWN` is always alone and means refuse or ask again:
  changes, private data, topics or periods outside the lists, a missing member, or more than three calls.
- An empty `toolCalls` still means that nothing was chosen. The table of answers above applies, and a plan that breaks
  these rules is dropped whole.
- Reserve at least `16384` as `X-Fitcore-Max-Input`. The usual 32768 is fine. The other reservation values are the same,
  including the 128 token output cap. The body may have 8192 bytes.
