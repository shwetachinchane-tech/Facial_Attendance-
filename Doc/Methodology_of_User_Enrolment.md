# Methodology of User Enrolment

## Purpose

This document explains how a new user is enrolled into the face-attendance system based on the actual implementation in `New.py` and `utils.py`.

Primary evidence:

- `RegistrationMode.capture()` in `New.py:686`
- `RegistrationMode.train()` in `New.py:711`
- `read_ids()` and `write_ids()` in `utils.py:97`
- `save_db()` in `utils.py:59`

## High-Level Enrolment Flow

```mermaid
flowchart TD
    A[Open Registration Screen] --> B[Enter Name]
    B --> C[Enter PID]
    C --> D[Choose image count]
    D --> E[Click Capture]
    E --> F[Create dataset folder data/dataset/PID_Name]
    F --> G[Store name to PID mapping in data/ids.json]
    G --> H[Capture multiple frames from live camera]
    H --> I[Save images into user dataset folder]
    I --> J[Click Train]
    J --> K[Detect face in each image]
    K --> L[Align face]
    L --> M[Generate feature vectors]
    M --> N[Average vectors per person]
    N --> O[Save trained database into embeddings]
```

## UI Entry Point

The enrolment workflow is exposed through the `RegistrationMode` class in `New.py:610`. The user enters:

- `Name` through `self.name`
- `PID` through `self.pid`
- `Images Count` through `self.count`

The three registration actions are:

- `Capture`
- `Train`
- `Delete All`

These buttons are wired in `New.py:639-646`.

## Step 1: User Provides Identity Metadata

When the user clicks `Capture`, the application reads:

- `name = self.name.text().strip()` in `New.py:687`
- `pid = self.pid.text().strip()` in `New.py:688`

If either value is missing, the system stops and shows a warning dialog in `New.py:689-690`.

This means enrolment is intentionally gated by two required identity fields:

- a human-readable name
- a PID used as the stable local identifier

## Step 2: Dataset Folder Creation

After validation, the system creates a person-specific dataset directory:

`data/dataset/<PID>_<Name>`

Implemented at `New.py:693-694`.

Example:

```text
data/dataset/1002_Shweta
```

This naming scheme is important because the later training logic parses the folder name back into the user label using:

`name = folder.split("_", 1)[1]` in `New.py:721`

So the enrolment method is not only collecting images. It is also defining the dataset structure expected by the training pipeline.

## Step 3: PID Mapping Storage

During capture, the system updates the persistent PID mapping:

- `ids = read_ids()` in `New.py:694`
- `ids[name] = pid` in `New.py:697`
- `write_ids(ids)` in `New.py:698`

The supporting utilities are:

- `read_ids()` in `utils.py:97-101`
- `write_ids()` in `utils.py:104-107`

The mapping is stored in:

```text
data/ids.json
```

This is separate from the face embedding database. The design decision here is clear:

- image dataset folders support model training
- `ids.json` preserves name-to-PID identity mapping

## Step 4: Multi-Image Capture from Live Camera

The capture loop runs in `New.py:700-704`.

For each iteration:

1. A frame is read from the registration camera stream using `self.camera.stream.read()`
2. If the frame exists, it is saved as a `.jpg`
3. The code waits `0.3` seconds before the next capture

The saved filename pattern is:

```text
<index>.jpg
```

inside the user dataset folder.

This means enrolment currently uses:

- repeated live-frame snapshots
- fixed time spacing
- no face-quality filtering at capture time

Quality control is deferred to the training stage.

## Step 5: Training Trigger

The enrolment process is not complete immediately after image capture. The user must click `Train`.

That training step:

- scans all folders under `data/dataset`
- builds one embedding centroid per enrolled person
- saves the resulting recognition database to disk

So enrolment is a two-stage pipeline:

1. dataset acquisition
2. embedding database generation

## Why This Methodology Works

The enrolment methodology is simple but effective because it separates concerns:

- capture stores raw evidence
- training filters and transforms that evidence
- runtime attendance uses only the trained embedding database

This reduces direct coupling between raw image storage and live recognition.

## Operational Characteristics

### Strengths

- Easy for an operator to understand
- PID mapping is persisted immediately
- Training can be repeated after more images are collected
- Raw dataset remains available for re-training

### Constraints

- Capture does not validate pose, blur, or face presence before saving
- Folder names are part of the identity pipeline, so renaming folders can affect training labels
- Multiple captures for the same user append more images to the same folder rather than creating a separate enrolment version

## Files and Folders Involved

```text
data/
  ids.json
  dataset/
    PID_Name/
      0.jpg
      1.jpg
      ...
embeddings/
  db_labels.json
  db_embeddings.npy
```

## Evidence Summary

- Registration UI and actions: `New.py:610-682`
- Capture pipeline: `New.py:686-708`
- PID persistence: `New.py:694-698`, `utils.py:97-107`
- Dataset naming convention: `New.py:693-694`
- Train handoff: `New.py:711-756`

