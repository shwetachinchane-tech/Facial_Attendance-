# Video Recording and Sessions

## Purpose

This document explains how the project handles video recording, session identifiers, snapshots, and CSV session outputs.

Primary evidence:

- session start in `New.py:480-490`
- session stop in `New.py:492-520`
- frame recording in `New.py:580-582`
- snapshots in `New.py:571-578`
- timestamp generation in `utils.py:122-123`

## Session Concept

The system is session-oriented. Each attendance run is assigned a unique session ID and produces its own outputs.

The session ID is created using:

`timestamp_tag()`

defined in `utils.py:122-123`.

The resulting format is:

```text
YYYYMMDD_HHMMSS
```

## Session Start Behavior

At the beginning of attendance:

- `attendance.session_id = timestamp_tag()` in `New.py:481`
- `attendance.start_time = time.time()` in `New.py:482`

The system then creates the recording output in `recordings/` using:

```python
self.writer = cv2.VideoWriter(
    f"recordings/{attendance.session_id}.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480)
)
```

from `New.py:485-489`.

## Video Recording Design

The attendance session records a processed display frame, not just the raw camera feed.

This is important because the recorded video includes:

- face boxes
- recognized labels

That happens because the code writes `display`, not the raw frame:

`self.writer.write(display)` in `New.py:581-582`

## Recording Format

Current implementation:

- codec: `mp4v`
- FPS: `20`
- frame size: `640 x 480`
- extension: `.mp4`

This aligns with the resized runtime frame pipeline.

## Snapshot Strategy

In addition to full video recording, the system takes periodic snapshots.

Configured by:

`SNAPSHOT_EVERY_S = 120`

in `New.py:67`.

Snapshot logic in `New.py:571-578`:

- checks elapsed time against `attendance.last_snapshot_time`
- writes a JPEG to `snapshots/`
- names the file with session ID and elapsed seconds

Example pattern:

```text
snapshots/<session_id>_<elapsed>.jpg
```

## Session Stop Behavior

When the session stops:

1. `self.recording = False`
2. video writer is released
3. per-user attendance rows are built
4. CSV is written
5. CSV is emailed

Implemented in `New.py:492-520`.

## CSV Output

The session CSV is written to:

```text
sessions/<session_id>.csv
```

as seen in `New.py:516-518`.

Each row contains:

- `name`
- `first_seen`
- `mid_seen`
- `last_seen`
- `status`

## Session Outputs Diagram

```mermaid
flowchart TD
    A[Start attendance] --> B[Generate session_id]
    B --> C[Open recordings/session_id.mp4]
    C --> D[Run live session]
    D --> E[Write processed frames]
    D --> F[Take periodic snapshots]
    D --> G[Collect attendance state]
    G --> H[Stop session]
    H --> I[Write sessions/session_id.csv]
    I --> J[Send email with CSV]
```

## Why This Design Is Useful

The session design provides:

- traceability through timestamp-based IDs
- replayable video evidence
- tabular attendance output
- periodic still-image checkpoints

This makes the system more auditable than a live-only attendance tool.

## Evidence Summary

- session ID creation: `New.py:481`, `utils.py:122-123`
- video writer setup: `New.py:485-489`
- frame recording: `New.py:580-582`
- snapshots: `New.py:571-578`
- CSV writing: `New.py:516-518`
- stop flow: `New.py:492-520`

