# routineContext integration

`engines/routine_context.py` parses the private `routineContext` object of `POST /api/ai/generate-routine`.
The file catalog mode in `main.py` calls it after internal authentication. The code below illustrates the contract.

```python
from engines.routine_context import RoutineContextError, parse_routine_context

def api_generate_routine(req: RoutineRequest, ...):
    context = req.routine_context
    req = req.model_copy(update={"routine_context": None})  # the raw object goes no further
    if file_catalog_mode:
        try:
            profile, recent_sets = parse_routine_context(context, req.user_id)
        except RoutineContextError:
            raise HTTPException(status_code=422, detail="Invalid routine context") from None
    # then the existing try block; only database mode calls get_user_profile_context / get_recent_sets
```

- Keep the explicit HTTPException handler before the generic 500 response.
- In file mode a missing or refused context is an error. Never fall back to the database or to an empty profile.
- In database mode ignore the field.
- `actorId == userId` proves that the two parts belong together, not who is calling. `InternalAiAccess` lets every
  request through when the server is not in production and has neither an OpenAI key nor an internal token, so file
  mode must also require `FITCORE_AI_INTERNAL_TOKEN`.
- The backend builds the object from its own records and must overwrite a `routineContext` sent by a client.

## Wire

```json
{"userId": "user-1", "timeAvailableMin": 45, "routineContext": {
  "version": 1, "actorId": "user-1",
  "profile": {"goal_type": "strength", "split_type": "pushPullLegs", "split_label": null,
    "experience_level": "intermediate", "equipment_access": ["BARBELL"],
    "strength_baseline": [{"exerciseId": "30", "exerciseNameSnapshot": "바벨 벤치프레스", "workingWeightKg": 100, "reps": 5}],
    "pain_areas": [{"body_part": "knees", "side": "left", "severity": "mild"}]},
  "recentSets": [{"exercise_id": "30", "exercise_name": "바벨 벤치프레스", "primary_muscle": "chest",
    "weight_kg": 82.5, "reps": 8, "rir": 2, "rpe": null, "is_failure": false,
    "equipment_type": "BARBELL", "movement_type": "COMPOUND"}]}}
```

- All four outer keys are required and no others are allowed. `profile` may be null, `recentSets` may be empty.
- Required inside: `goal_type`, `split_type`, `exercise_name`, `reps`. Other fields may be null or absent and then get
  the default of the database loader. Send `pain_areas` whenever it exists: an absent list means no injuries.
- Unknown and camelCase keys are refused. A pain area is named by `body_part` or by the stored key `area`, not both.
- Exception: `strength_baseline` is the stored JSON (array, object or JSON string), so its entries may use the camelCase
  keys that `db_queries.py` reads. Entries without weight or reps are skipped. Unknown entry keys are dropped, not refused.
- Types are strict: no numeric strings, no `0`/`1` for booleans, `8.0` is not a valid `reps`, `exercise_id` is a string.
- Limits: 90 sets, 500 entries in any other list, 255 characters per text, numbers from 0 to 10000.
- Text may not contain braces, line breaks or control characters, because `build_system_prompt` puts it into a prompt
  template. The database loader has no such check, so there a brace in an exercise name still breaks the template.
