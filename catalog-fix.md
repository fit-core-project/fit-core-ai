# Routine catalog preflight fix (2026-12-29)

ROUTINE is now reported ready only when a configured, read-only exercise catalog file passes every check. A bad file
stops the routine before any claim or model call. DIET, WORKOUT and SUPPLEMENT do not depend on it.

With a verified file the routine needs no SQL table. The backend sends the profile and the recent sets with each request.

**Before ROUTINE is opened in production**, the backend must already send `routineContext`. Readiness cannot see whether
it does: with a valid file and an older backend, ROUTINE is reported ready and every routine request ends in 422. Deploy
the backend first. Without a file the object is ignored.

## The fault, reproduced offline

Production settings, fake key, name lookup and `httpx.post` blocked. Push, 60 min, chest / front-deltoids / triceps,
readiness normal, goal hypertrophy.

| User database | First failure | Model calls |
|---|---|---|
| Empty SQLite file | `no such table: user_profiles` | 0 |
| Profile and history tables present, no `exercise_tier` | `no such table: exercise_tier` | 0 |

- `exercise_tier` was read from `DATABASE_URL` in two places: the candidate query and a join in the workout history.
- `GET /internal/ai/paid-readiness` reported ROUTINE as ready without looking at the catalog.

## The fix

- `FITCORE_AI_EXERCISE_CATALOG_PATH` (absolute) and `FITCORE_AI_EXERCISE_CATALOG_SHA256` select the file. "Signed" is
  implemented as this configured SHA-256 of the whole file. There is no separate cryptographic signature.
- Checked on every routine request and readiness call: checksum, exactly 174 rows, columns, unique ids, names, known
  muscle, and non-empty equipment and pain values. SQLite opens it read-only and never creates it.
- If either setting is present, only the file is used. It never falls back to the SQL table.
- With the file, the routine reads no user data from SQL. `exercise_tier`, `user_profiles`, `workout_sessions`,
  `workout_sets` and `routine_feedback` may all be missing. The profile and the recent sets come only from the
  `routineContext` of the authenticated backend. If it is missing or invalid, the request ends in 422 before any claim and
  nothing is looked up in SQL instead. The wire contract is in `docs/openai-runtime.md`.
- Feedback is still written to `DATABASE_URL`, but the file routine does not read it, so feedback ranking is unavailable
  there even when `ENABLE_FEEDBACK_AWARE_RANKING` is on.
- Spending claims are separate. Without `FITCORE_AI_CLAIM_URL` they still use the SQL ledger, and then no feature is
  reported ready.
- If neither setting is present, all tables are read from SQL as before, a failed profile or history query still stops the
  routine, and ROUTINE is not reported ready.
- `scripts/build_exercise_catalog.py <new file>` builds the file from the tracked spreadsheet and prints both settings.

## Evidence

All offline: in-memory claim service, stubbed model reply, no real key.

| Check | Result |
|---|---|
| Push request with a synthetic 174-row file, valid context, every SQL table dropped | 1 signed ROUTINE claim, 1 stubbed dispatch, `SETTLED`, not a fallback, no database connection |
| Same request with a file built from the spreadsheet | same result |
| Empty, 173 or 175 rows, bad values, missing, zero bytes, not SQLite, wrong checksum, partial settings | 500, `UNUSED`, 0 claims, 0 dispatches, other three features stay ready |
| The same with a valid SQL table present | still refused, so there is no silent fallback |
| `parse-log` with a broken catalog | dispatched and `SETTLED` |
| Context and SQL hold different profiles and histories for the same user | only the context reaches the prompt and the loads, no database connection |
| Injury in the context | its exercises are removed from the candidates and the routine |
| Null profile and empty history, sent explicitly | accepted, not filled from SQL |
| Context missing, incomplete, for another user, over 90 sets, or with an unknown or camelCase key | 422, `UNUSED`, 0 claims, 0 dispatches, no database connection |
| No internal token, also in keyless local development | 403, 0 claims, 0 dispatches |
| Marked context on success, on fallback and when refused | in no response, log, output, claim or new file |
| No file, SQL catalog present, `user_profiles` or `workout_sessions` missing | 500, 0 claims, 0 dispatches |
| File and SQL table given the same rows | identical candidates |
| Feedback | stored in the user database, changes the ranking without a file, does not change it with one |

Test runs: see the end of this file.

## Limits

- The spreadsheet has no `substitute_exercise_ids`, so that column is empty in the file. If the production table has a
  substitute mapping, its bonus and extra candidates are lost while the file is used. Pain and equipment filters are
  unaffected.
- The spreadsheet's fingerprint `811ca0dc8ae22b7e` equals the one recorded from the database on 2026-11-10 in
  `docs/reviews/2026-11-10/reports/routine_after.md`. It covers id, primary muscle, equipment, pain triggers and movement
  type, not names or tiers.
- The recent sets are used as sent. The file does not fill in their muscle, equipment or movement type, and nobody here
  checks that they are the latest working sets.
- `scripts/` is not in the image, so the file must be built before deployment and mounted read-only.
- Not tested: a real MariaDB, the container image, the live claim service, a live model.

## Test runs

- `tests/test_exercise_catalog.py`: 42 passed.
- Catalog, readiness, dispatch, reservation, cost, image, routine and feedback suites: 1134 passed.
