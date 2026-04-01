# Attendance Logic

## Purpose

This document explains the implemented attendance logic, including session timing, presence criteria, and status derivation.

Primary evidence:

- timing configuration in `New.py:58-68`
- session start/stop in `New.py:468-520`
- runtime marking in `New.py:533-564`
- analytics status derivation in `New.py:820-841`

## Attendance Philosophy in This Project

Attendance is not awarded by a single momentary detection.

Instead, the code uses time-window logic across the session:

- first window
- middle window
- last window

The final CSV considers a user `Present` only if they are seen in both the first and last windows.

Implemented in `New.py:501-514`.

## Session Duration

The total attendance session length is controlled by:

`SESSION_MAX_S = 3600`

in `New.py:61`.

This means the default session duration is:

- 3600 seconds
- 60 minutes
- 1 hour

## Time Windows

The attendance windows are defined as ratios of the total session duration:

- `FIRST_END_RATIO = 0.20` in `New.py:62`
- `MID_START_RATIO = 0.40` in `New.py:63`
- `MID_END_RATIO = 0.60` in `New.py:64`
- `LAST_START_RATIO = 0.80` in `New.py:65`

For a 60-minute session, that becomes:

- first window: `0 to 12 min`
- middle window: `24 to 36 min`
- last window: `48 to 60 min`

## Session Start

When the operator clicks Start:

1. session state is reset
2. `session_id` is created from the current timestamp
3. `start_time` is stored
4. `all_users` is populated from the loaded database labels
5. recording starts

Implemented in `New.py:480-490`.

## Live Marking Logic

During each live processed frame:

- elapsed time is computed
- elapsed ratio is computed as `elapsed / SESSION_MAX_S`
- recognized faces are mapped into attendance windows

Implemented in `New.py:533-564`.

The key marking logic is:

```python
if ratio <= FIRST_END_RATIO:
    attendance.seen_first[name] = True
if MID_START_RATIO <= ratio <= MID_END_RATIO:
    attendance.seen_mid[name] = True
if ratio >= LAST_START_RATIO:
    attendance.seen_last[name] = True
```

from `New.py:557-564`.

## Final Presence Rule

When the session ends, the code computes:

```python
present = (
    attendance.seen_first.get(name, False)
    and attendance.seen_last.get(name, False)
)
```

from `New.py:503-506`.

This means:

- first + last = `Present`
- anything else = `Absent` in the CSV

The middle checkpoint is recorded but is not required for CSV-level presence.

## Auto-Stop Logic

Attendance auto-stops when:

`elapsed >= SESSION_MAX_S`

in `New.py:537-540`.

So the session duration is bounded explicitly by the configured session length.

## Analytics Status Logic

The analytics screen uses a slightly richer interpretation than the CSV:

- `Present` if `first and last`
- `Partial` if `first or mid`
- `Absent` otherwise

Implemented in `New.py:825-830`.

This distinction is useful:

- CSV gives the final formal attendance result
- analytics gives an operator-facing live progress view

## Attendance Logic Diagram

```mermaid
flowchart TD
    A[Start session] --> B[Reset attendance state]
    B --> C[Run live recognition]
    C --> D{Recognized face?}
    D -- No --> E[No attendance update]
    D -- Yes --> F{Current time window}
    F --> G[Mark first_seen]
    F --> H[Mark mid_seen]
    F --> I[Mark last_seen]
    C --> J{Session time >= SESSION_MAX_S?}
    J -- No --> C
    J -- Yes --> K[Stop session]
    K --> L[Present if first_seen and last_seen]
    L --> M[Write CSV]
```

## What Happens When You Click Start

From a user perspective, clicking Start does the following:

1. checks camera availability
2. checks if the trained embedding DB exists
3. resets the attendance state
4. starts the session clock
5. starts video recording
6. begins recognition-based window marking

Evidence is in `New.py:468-490`.

## Evidence Summary

- configuration: `New.py:58-68`
- start/stop lifecycle: `New.py:468-520`
- live marking: `New.py:533-564`
- final CSV status rule: `New.py:501-514`
- analytics status logic: `New.py:820-841`

