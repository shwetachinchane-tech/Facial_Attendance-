# Real-Time Recognition

## Purpose

This document explains how the project performs live recognition during attendance sessions.

Primary evidence:

- attendance frame loop in `New.py:524-595`
- database loading in `New.py:434-436`
- best-match function in `utils.py:82-91`

## Runtime Preconditions

Real-time recognition begins only after:

1. a working camera stream is connected
2. embeddings have already been trained and saved
3. an attendance session has been started

This gating is enforced in `CameraView.start_attendance()` in `New.py:468-490`.

## Runtime Recognition Loop

The live recognition pipeline is executed in `CameraView._update_frame()` on a Qt timer every 30 ms:

- timer setup in `New.py:428-430`
- frame loop in `New.py:524-595`

## Recognition Pipeline

```mermaid
flowchart TD
    A[Read RTSP frame] --> B[Resize to 640x480]
    B --> C{Attendance running?}
    C -- No --> D[Display frame only]
    C -- Yes --> E[Face detection]
    E --> F[Align detected face]
    F --> G[Extract embedding]
    G --> H[Normalize embedding]
    H --> I[Compare against DB]
    I --> J{Score >= threshold?}
    J -- Yes --> K[Recognized name]
    J -- No --> L[Unknown]
    K --> M[Update attendance windows]
    K --> N[Draw label and box]
    L --> N
```

## Database Loading

At session start, the system refreshes the recognition DB using:

`self.labels, self.db_embs = load_db()` in `New.py:434-436`

This ensures recognition runs against the latest saved model.

## Matching Function

Recognition uses `best_match()` from `utils.py:82-91`.

This function:

- computes cosine similarity between the live embedding and all stored database embeddings
- selects the best similarity
- returns either the matched label or `Unknown`

The threshold check is:

`if score >= threshold:`

from `utils.py:89`.

The attendance code passes:

`MATCH_THRESHOLD`

defined as `0.5` in `New.py:68`, used in `New.py:553-555`.

## Recognition Output

For every detected face, the system produces:

- a predicted name, or
- `Unknown`

If recognized:

- attendance state is updated

Regardless of known/unknown status:

- the bounding box is drawn
- the label is rendered on-screen

Drawing is implemented in `New.py:566-569`.

## Unknown Handling

If the best similarity score is below threshold:

- `best_match()` returns `Unknown`
- the face is displayed but not credited to attendance

This is an important runtime safeguard that prevents forced classification into the nearest known identity.

## Performance Characteristics

The recognition loop combines:

- frame polling
- resize
- detection
- alignment
- feature extraction
- cosine matching
- rendering

all inside one timer-driven update path.

This is computationally heavier than simple motion capture, but simpler to reason about because the logic is centralized in one function.

## Current Recognition Model

The runtime database stores one centroid per enrolled person, not all raw image embeddings. Therefore live recognition compares against person-level prototypes.

That makes recognition:

- faster
- smaller in memory
- easier to maintain

but can reduce robustness for highly variable pose/lighting cases.

## Evidence Summary

- runtime loop: `New.py:524-595`
- DB reload: `New.py:434-436`
- threshold usage: `New.py:553-555`
- match function: `utils.py:82-91`
- label drawing: `New.py:566-569`

