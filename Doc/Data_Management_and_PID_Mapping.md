# Data Management and PID Mapping

## Purpose

This document explains how the project manages data on disk and how PID mapping is implemented.

Primary evidence:

- `read_ids()` and `write_ids()` in `utils.py:97-107`
- registration capture in `New.py:686-708`
- embedding storage in `utils.py:59-74`
- session output in `New.py:514-520`

## Storage Strategy

The project uses local filesystem-based data management. There is no SQL or NoSQL database in the implementation.

Main data areas:

```text
data/
  ids.json
  dataset/
embeddings/
models/
recordings/
sessions/
snapshots/
camera_config.json
```

## Data Categories

### 1. Identity Metadata

Identity metadata is stored in:

```text
data/ids.json
```

This file is accessed by:

- `read_ids()` in `utils.py:97-101`
- `write_ids()` in `utils.py:104-107`

The structure is a JSON object mapping:

```json
{
  "Shweta": "1002",
  "Mike": "1001"
}
```

So the current implementation maps:

- key: user name
- value: PID

## PID Mapping Workflow

During user capture:

1. the code loads the current JSON mapping using `read_ids()`
2. it inserts or updates `ids[name] = pid`
3. it writes the full mapping back using `write_ids()`

Implemented in `New.py:694-698`.

This means PID mapping is updated at enrolment time, not during training and not during attendance.

## Dataset Storage

Captured face images are stored under:

```text
data/dataset/<PID>_<Name>/
```

Implemented in `New.py:693-704`.

This folder structure is important because:

- the PID is preserved in the folder name
- the user label used for training is derived from the folder name

Training later reads:

`name = folder.split("_", 1)[1]` in `New.py:721`

So the dataset path acts as both:

- physical image storage
- weak metadata structure

## Embedding Database Storage

The trained recognition database is stored in:

- `embeddings/db_labels.json`
- `embeddings/db_embeddings.npy`

Handled by:

- `save_db()` in `utils.py:59-63`
- `load_db()` in `utils.py:66-74`

This is a deliberate split:

- labels are stored in JSON for readability
- embeddings are stored in NumPy binary format for efficient loading

## Session Data Storage

Each attendance session writes:

- a video file in `recordings/`
- a CSV file in `sessions/`
- periodic image snapshots in `snapshots/`

Evidence:

- recording setup in `New.py:485-489`
- CSV output in `New.py:516-518`
- snapshots in `New.py:571-578`

## Camera Configuration Storage

The selected camera source is saved in:

```text
camera_config.json
```

Managed by:

- `load_camera_source()` in `New.py:71-80`
- `save_camera_source()` in `New.py:83-85`

This is separate from the attendance and identity data.

## Data Lifecycle

```mermaid
flowchart TD
    A[User enters Name and PID] --> B[data/ids.json updated]
    A --> C[data/dataset/PID_Name created]
    C --> D[Images captured]
    D --> E[Training]
    E --> F[embeddings/db_labels.json]
    E --> G[embeddings/db_embeddings.npy]
    H[Attendance session start] --> I[recordings/session.mp4]
    H --> J[snapshots/*.jpg]
    H --> K[sessions/session.csv]
```

## Data Consistency Model

The project uses pragmatic file-based consistency rather than transactional guarantees.

This means:

- `ids.json` is rewritten as a whole file
- embeddings are overwritten when training completes
- session outputs are written per session ID

There is no rollback mechanism if power loss or interruption occurs mid-write.

## Reset Behavior

The `delete_all()` method in `RegistrationMode` removes the entire `data` folder tree in `New.py:758-765`.

This deletes:

- `data/dataset`
- `data/ids.json`

It does not directly remove:

- `embeddings/`
- `recordings/`
- `sessions/`
- `snapshots/`

So a complete system reset is not the same as a `data` folder reset.

## Design Implications of PID Mapping

### What the current mapping supports well

- simple lookup from name to PID
- persistence across runs
- human-readable storage

### What it does not currently do

- reverse PID-to-name lookup as a primary structure
- uniqueness validation on PID entry
- duplicate-name conflict prevention
- synchronization between `ids.json` and folder renaming

## Evidence Summary

- PID read/write: `utils.py:97-107`
- PID update during capture: `New.py:694-698`
- dataset layout: `New.py:693-704`
- embedding DB persistence: `utils.py:59-74`
- session CSV persistence: `New.py:516-518`
- camera config persistence: `New.py:71-85`

