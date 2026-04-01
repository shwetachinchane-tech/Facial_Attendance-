# Architecture

## Purpose

This document describes the implemented software architecture of the project based on the current code in `New.py` and `utils.py`.

Primary evidence:

- `MainWindow` in `New.py:893`
- `RegistrationMode` in `New.py:610`
- `CameraView` in `New.py:400`
- `AnalyticsMode` in `New.py:771`
- utility layer in `utils.py:24-123`

## System View

The application is a desktop GUI attendance system built around:

- a Qt user interface
- an RTSP camera stream
- YuNet face detection
- SFace feature extraction
- a local embedding database
- file-based persistence for datasets, sessions, models, and camera configuration

## Architectural Layers

```mermaid
flowchart TD
    A[UI Layer] --> B[Application Logic Layer]
    B --> C[Vision Pipeline Layer]
    B --> D[Persistence Layer]
    C --> E[OpenCV YuNet]
    C --> F[OpenCV SFace]
    D --> G[data]
    D --> H[embeddings]
    D --> I[recordings]
    D --> J[sessions]
    D --> K[snapshots]
    D --> L[camera_config.json]
```

## 1. UI Layer

The UI layer is built around Qt widgets from PySide6 and organized into three major views in `MainWindow`:

- `RegistrationMode`
- Attendance view containing `CameraView`
- `AnalyticsMode`

Implemented in `New.py:920-978`.

Navigation is handled with `QStackedWidget` in `New.py:920` and view buttons in `New.py:980-987`.

## 2. Application Logic Layer

The central application logic lives in `New.py` and coordinates:

- camera connection and validation
- enrolment
- training
- attendance session control
- analytics updates
- session export and email delivery

This logic is distributed across:

- top-level configuration and helpers in `New.py:49-133`
- camera/session behavior in `CameraView`
- data capture and training in `RegistrationMode`
- analytics rendering in `AnalyticsMode`

## 3. Vision Pipeline Layer

The vision layer is split between:

- detection with YuNet
- alignment and embedding extraction with SFace
- cosine-similarity matching against the local embedding database

Model bootstrapping is implemented through:

- `ensure_models()` in `utils.py:24-35`
- `create_detector()` in `utils.py:38-48`
- `create_recognizer()` in `utils.py:51-53`

Recognition-time processing happens in `CameraView._update_frame()` in `New.py:524-595`.

## 4. Persistence Layer

The project uses local filesystem storage rather than a database server.

Important storage areas observed in the repository:

```text
data/
  dataset/
  ids.json
embeddings/
models/
recordings/
sessions/
snapshots/
camera_config.json
```

These directories are visible in the project structure and are actively referenced by the code.

## Core Runtime Components

### MainWindow

`MainWindow` is the composition root of the application in `New.py:893-1095`.

Responsibilities:

- validate/fallback camera source at startup
- construct the main UI pages
- coordinate the top-level camera source dialog
- expose attendance control buttons and status

### CameraView

`CameraView` in `New.py:400-604` is the most important runtime component.

Responsibilities:

- own the live stream object
- run the frame timer
- run face detection and recognition
- manage attendance session lifecycle
- write recordings and snapshots
- render video frames into the UI

### RegistrationMode

`RegistrationMode` in `New.py:610-765` encapsulates:

- dataset capture
- PID mapping creation
- embedding training
- destructive reset of the `data` folder

### AnalyticsMode

`AnalyticsMode` in `New.py:771-851` reads shared attendance state and displays:

- per-user status
- class percentage
- a generated attendance graph

## Shared State Design

Attendance state is managed through a singleton-style object:

- `AttendanceState` class in `New.py:377-391`
- `attendance = AttendanceState()` in `New.py:392`

This shared object is used by:

- `CameraView` for session updates
- `AnalyticsMode` for display
- `MainWindow` for status text

## Camera Architecture

The camera system is separated into:

- camera source persistence and validation in `New.py:71-133`
- RTSP stream reading in `RTSPVideoStream` in `New.py:321-370`
- UI-facing camera consumption in `CameraView`

This is a useful architectural choice because it isolates low-level stream access from attendance logic.

## Training Architecture

Training is manual and operator-driven:

1. Capture multiple images into `data/dataset`
2. Click `Train`
3. Scan all user folders
4. Detect and align faces
5. Build mean embeddings per person
6. Save the final recognition DB

This design makes training deterministic and local to the current machine.

## Session Architecture

Attendance sessions are session-scoped rather than continuously global.

On each session start:

- state is reset
- a unique timestamp-based session ID is created
- a fresh video file is started

On stop:

- session CSV is written
- email is dispatched

This session-oriented architecture is implemented in `New.py:468-520`.

## Architectural Strengths

- Simple deployment model
- No external database dependency
- Clear separation between dataset storage and embedding DB
- Reusable detector/recognizer utilities
- Session state is explicit and observable

## Architectural Limitations

- Shared global attendance state increases coupling
- Filesystem storage is simple but not transactional
- Training and inference both happen on the same application runtime
- Email credentials and camera source configuration are held in local code/config rather than a secrets layer

## Evidence Summary

- App composition: `New.py:893-1095`
- Shared state: `New.py:377-392`
- Vision utilities: `utils.py:24-91`
- Registration pipeline: `New.py:610-765`
- Attendance runtime: `New.py:466-595`
- Analytics: `New.py:771-851`

