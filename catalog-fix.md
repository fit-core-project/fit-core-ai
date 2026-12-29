# Routine catalog preflight fix (2026-12-29)

ROUTINE is now reported ready only when a configured, read-only exercise catalog file passes every check. A bad file
stops the routine before any claim or model call. DIET, WORKOUT and SUPPLEMENT do not depend on it.

**Before ROUTINE is opened in production**, someone must confirm that `DATABASE_URL` has `user_profiles`,
`workout_sessions` and `workout_sets`. The file replaces `exercise_tier` only, and readiness opens no database, so it
cannot see that these are missing.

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
- If neither is present, the SQL table works as before, but ROUTINE is not reported ready.
- Profile, history, feedback writes and feedback ranking still use `DATABASE_URL`. A failed profile query still stops the
  routine, because the profile holds saved injuries.
- `scripts/build_exercise_catalog.py <new file>` builds the file from the tracked spreadsheet and prints both settings.

## Evidence

All offline: in-memory claim service, stubbed model reply, no real key.

| Check | Result |
|---|---|
| Push request with a synthetic 174-row file, user database without `exercise_tier` | 1 signed ROUTINE claim, 1 stubbed dispatch, `SETTLED`, not a fallback |
| Same request with a file built from the spreadsheet | same result |
| Empty, 173 or 175 rows, bad values, missing, zero bytes, not SQLite, wrong checksum, partial settings | 500, `UNUSED`, 0 claims, 0 dispatches, other three features stay ready |
| The same with a valid SQL table present | still refused, so there is no silent fallback |
| `parse-log` with a broken catalog | dispatched and `SETTLED` |
| Missing `user_profiles` or `workout_sessions` with a valid file | 500, 0 claims, 0 dispatches |
| File and SQL table given the same rows | identical candidates |
| Feedback | stored in the user database, changes the ranking, catalog file unchanged |

Test runs: see the end of this file.

## Limits

- The spreadsheet has no `substitute_exercise_ids`, so that column is empty in the file. If the production table has a
  substitute mapping, its bonus and extra candidates are lost while the file is used. Pain and equipment filters are
  unaffected.
- The spreadsheet's fingerprint `811ca0dc8ae22b7e` equals the one recorded from the database on 2026-11-10 in
  `docs/reviews/2026-11-10/reports/routine_after.md`. It covers id, primary muscle, equipment, pain triggers and movement
  type, not names or tiers.
- With the file, each past set is one history record. The SQL join can return a set twice when two rows share a name.
- `scripts/` is not in the image, so the file must be built before deployment and mounted read-only.
- Not tested: a real MariaDB, the container image, the live claim service, a live model.

## Test runs

- `tests/test_exercise_catalog.py`: 42 passed.
- Catalog, readiness, dispatch, reservation, cost, image, routine and feedback suites: 1134 passed.
