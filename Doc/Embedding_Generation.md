# Embedding Generation

## Purpose

This document explains how the project generates facial embeddings and how those embeddings are stored for later recognition.

Primary evidence:

- training pipeline in `New.py:711-756`
- embedding DB save/load in `utils.py:59-74`

## What an Embedding Means in This Project

An embedding is a numeric vector representation of a face produced by the SFace recognizer.

In this system:

- each usable training image produces one normalized embedding
- multiple embeddings for one person are averaged into one person-level template
- the final templates are stored as the recognition database

## Generation Pipeline

### Step 1: Scan dataset folders

Training iterates over all subfolders inside `data/dataset` in `New.py:717-720`.

Each folder corresponds to one enrolled person.

### Step 2: Read training images

Each image file is loaded using OpenCV in `New.py:723-726`.

### Step 3: Detect a face

YuNet detection is run on the image in `New.py:728-734`.

If no face is found, the image is skipped.

### Step 4: Align the face

The highest-confidence detected face is aligned using:

`a = r.alignCrop(img, face)` in `New.py:735`

### Step 5: Extract the embedding

The aligned face is converted to a feature vector using:

`e = r.feature(a).reshape(-1)` in `New.py:736`

### Step 6: Normalize the embedding

Normalization is applied in `New.py:737`.

### Step 7: Aggregate per person

All valid embeddings for one folder are collected into `feats`.

If there are at least 5 usable embeddings:

- a mean vector is computed in `New.py:740`
- the mean vector is normalized again in `New.py:741`
- it is stored as that person's final template

## Person-Level Template Strategy

This codebase does not store every single image embedding for runtime recognition.

Instead, it stores one centroid per person.

That design is implemented here:

```python
m = np.mean(feats, 0)
m /= np.linalg.norm(m) + 1e-8
labels.append(name)
embs.append(m)
```

from `New.py:740-743`.

This has two major consequences:

### Advantages

- smaller recognition database
- faster runtime matching
- reduced memory use

### Tradeoffs

- less representation of intra-person variability
- outlier training images can influence the centroid

## Minimum Data Requirement

The code requires:

`if len(feats) >= 5:` in `New.py:739`

So at least 5 usable face embeddings are required before a person is included in the trained database.

This acts as a basic data sufficiency threshold.

## Storage Format

After training, embeddings are written using:

`save_db(labels, np.vstack(embs))` in `New.py:747`

The persistence layer in `utils.py:59-63` stores:

- labels in `embeddings/db_labels.json`
- vectors in `embeddings/db_embeddings.npy`

This split is practical:

- JSON is readable and easy to inspect
- NumPy binary is fast for vector loading

## Embedding Generation Diagram

```mermaid
flowchart TD
    A[Dataset images] --> B[Face detection]
    B --> C[Face alignment]
    C --> D[Feature extraction]
    D --> E[Embedding normalization]
    E --> F[Collect embeddings per person]
    F --> G{At least 5?}
    G -- No --> H[Skip person]
    G -- Yes --> I[Average embeddings]
    I --> J[Normalize centroid]
    J --> K[Save labels and embeddings]
```

## Runtime Dependency on Training

The attendance system depends directly on this generated embedding database.

At attendance start:

- `self.reload_db()` is called in `New.py:475`
- if no labels or embeddings are found, attendance cannot start in `New.py:476-477`

So embedding generation is not optional. It is the recognition foundation.

## Evidence Summary

- training loop: `New.py:711-756`
- minimum usable embeddings rule: `New.py:739`
- centroid computation: `New.py:740-743`
- database save: `New.py:747`, `utils.py:59-63`
- database load: `utils.py:66-74`

