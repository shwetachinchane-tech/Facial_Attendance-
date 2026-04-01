# Face Detection (YuNet)

## Purpose

This document explains how YuNet face detection is implemented in the project.

Primary evidence:

- model definition in `utils.py:12-21`
- detector creation in `utils.py:38-48`
- inference usage in `New.py:542-545`
- training-time detection in `New.py:728-734`

## Detector Model Source

The project uses the OpenCV Zoo YuNet ONNX model:

- filename: `face_detection_yunet_2023mar.onnx`
- declared in `utils.py:13-16`

The `ensure_models()` helper in `utils.py:24-35` guarantees the detector model exists inside the `models/` directory and downloads it if missing.

## Detector Construction

The detector is created through:

`create_detector(yunet_path, input_size=(320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000)`

implemented in `utils.py:38-48`.

It uses:

`cv2.FaceDetectorYN_create(...)`

with these important parameters:

- `input_size`
- `score_threshold=0.6`
- `nms_threshold=0.3`
- `top_k=5000`

## Where Detection Is Used

YuNet is used in two separate system phases.

### 1. During training

In `RegistrationMode.train()`:

- each dataset image is loaded with OpenCV
- detector input size is updated to match the image
- faces are detected
- the highest-scoring face is selected

Evidence in `New.py:723-736`.

### 2. During attendance

In `CameraView._update_frame()`:

- the live frame is resized to `640 x 480`
- detector input size is set to `(640, 480)`
- face detection is run on each processed frame

Evidence in `New.py:531-545`.

## Detection Pipeline

```mermaid
flowchart TD
    A[Input image or frame] --> B[Set detector input size]
    B --> C[YuNet detect]
    C --> D{Faces found?}
    D -- No --> E[Skip recognition]
    D -- Yes --> F[Pick each face in attendance]
    D -- Yes --> G[Pick top scoring face in training]
```

## Training-Time Face Selection

Training uses only one face per image:

`face = faces[np.argmax(faces[:, 14])]` in `New.py:734`

This means the code assumes:

- the most confident detection is the subject face
- each training image should contribute one dominant face

This is a practical simplification for classroom enrolment data.

## Attendance-Time Face Selection

In attendance mode, the code loops through all detected faces:

`for f in faces:` in `New.py:547`

This supports multi-person presence in the frame.

Each detected face then moves into:

- alignment
- feature extraction
- database matching

## Input Resolution Handling

Detection input size is explicitly controlled:

- training: dynamic image size from each dataset image in `New.py:728`
- attendance: fixed `640 x 480` in `New.py:531` and `New.py:543`

This is important because `FaceDetectorYN` expects the detector input size to match the image dimensions being processed.

## Detector Output Usage

After detection:

- bounding-box coordinates are used for drawing in attendance
- the selected face object is passed to SFace `alignCrop`

Drawing is implemented in `New.py:566-569`.

## Practical Role of YuNet in This Project

YuNet acts as the front-end gatekeeper for all downstream face operations.

Without a successful face detection:

- no alignment happens
- no embedding is generated
- no recognition decision is made

So the quality and reliability of detection directly affect:

- enrolment quality
- recognition stability
- attendance completeness

## Strengths of the Current Use

- consistent detector API for both training and runtime
- confidence-based filtering through model output
- multi-face handling during attendance
- simple integration through OpenCV

## Limitations of the Current Use

- no explicit low-quality-image rejection during capture
- no custom per-scene threshold tuning in runtime beyond the detector defaults
- training assumes the highest-confidence face is always the correct person

## Evidence Summary

- model registration: `utils.py:12-21`
- detector bootstrap: `utils.py:24-48`
- training detection use: `New.py:723-736`
- attendance detection use: `New.py:531-569`

