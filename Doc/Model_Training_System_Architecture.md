# Model Training System Architecture

## Purpose

This document explains the architecture of the implemented training system that converts enrolled face images into the runtime embedding database.

Primary evidence:

- `RegistrationMode.train()` in `New.py:711-756`
- model helpers in `utils.py:24-53`
- embedding persistence in `utils.py:59-74`

## Training System Role

The training system is not training a deep neural network from scratch.

Instead, it is constructing a local recognition database by:

- using pretrained YuNet and SFace models
- processing local face images
- computing person-level embedding centroids

So in this project, "training" means:

- building the face embedding reference database

not:

- gradient-based model fitting

## Training Architecture Overview

```mermaid
flowchart TD
    A[data/dataset folders] --> B[Load models]
    B --> C[For each person folder]
    C --> D[For each image]
    D --> E[Detect face]
    E --> F[Align face]
    F --> G[Extract embedding]
    G --> H[Normalize embedding]
    H --> I[Collect person embeddings]
    I --> J{Usable count >= 5?}
    J -- No --> K[Skip person]
    J -- Yes --> L[Compute mean embedding]
    L --> M[Normalize centroid]
    M --> N[Append label and centroid]
    N --> O[Save DB to embeddings/]
```

## Model Bootstrapping

The training system depends on two pretrained ONNX models:

- YuNet detector
- SFace recognizer

The model bootstrap path is:

- `ensure_models()` in `utils.py:24-35`
- `create_detector()` in `utils.py:38-48`
- `create_recognizer()` in `utils.py:51-53`

In the training routine, both are instantiated locally:

`y, s = ensure_models()` in `New.py:712`

`d = create_detector(y)` and `r = create_recognizer(s)` in `New.py:713-715`

## Dataset Traversal

The training routine iterates through each person folder under `data/dataset`:

`for folder in os.listdir("data/dataset"):` in `New.py:717`

For each folder:

- the folder must be a directory
- the label is extracted from the folder name

This gives a folder-driven training architecture.

## Per-Image Processing

Each image undergoes:

1. image loading
2. detection
3. top-face selection
4. alignment
5. feature extraction
6. normalization

Evidence:

- image read: `New.py:723-726`
- detection: `New.py:728-734`
- alignment and extraction: `New.py:735-737`

## Aggregation Strategy

The training system aggregates multiple image embeddings for one user into one centroid:

`m = np.mean(feats, 0)` in `New.py:740`

and then normalizes again:

`m /= np.linalg.norm(m) + 1e-8` in `New.py:741`

This is the main architectural design choice of the training subsystem.

It means the deployed model is:

- label list
- centroid matrix

not:

- raw image archive lookup at runtime
- classifier logits
- deep network fine-tuning

## Data Sufficiency Rule

The rule:

`if len(feats) >= 5:`

in `New.py:739` acts as a minimal quality gate.

Any person with fewer than 5 usable face embeddings is excluded from the generated DB.

## Output Artifacts

The training output is created by:

`save_db(labels, np.vstack(embs))` in `New.py:747`

This writes:

- `embeddings/db_labels.json`
- `embeddings/db_embeddings.npy`

through `utils.py:59-63`.

## Runtime Relationship

The recognition system later uses:

- `load_db()` in `utils.py:66-74`
- `best_match()` in `utils.py:82-91`

Therefore the training system is architecturally upstream of:

- live attendance
- real-time recognition
- analytics

If training has not been completed successfully, attendance is blocked in `New.py:475-477`.

## Training System Characteristics

### Architectural strengths

- lightweight and local
- no heavy retraining cycle
- simple persistence format
- deterministic pipeline
- easy to rerun after new data capture

### Architectural limitations

- no versioning of embedding databases
- no incremental update per user only; the full dataset is rescanned
- no automatic outlier rejection among person embeddings
- no separate evaluation/validation dataset stage

## Evidence Summary

- training function: `New.py:711-756`
- model bootstrap: `utils.py:24-53`
- embedding save/load: `utils.py:59-74`
- match-time dependency: `utils.py:82-91`, `New.py:475-477`

