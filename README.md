# Intelligent Real-Time Surveillance System: YOLO Detection, Persistent Tracking, and Rule-Based Event Analysis

A modular Python-based intelligent video surveillance prototype developed as a **B.Tech Project** at the **Department of Computer Engineering, National Institute of Technology (NIT), Kurukshetra** (Project Supervisor: **Dr. R. K. Aggarwal**).

Modern closed-circuit television (CCTV) deployments generate large volumes of video that are difficult to monitor continuously by hand. Frame-level object detection alone only identifies *what* objects appear in an individual frame; it does not capture *where* an object moves over time, *how long* it remains in a region, or *whether* a crossing or stationary object represents an event of interest. This project bridges frame-level detection and event-level monitoring by combining Ultralytics YOLO detection (`yolo26n.pt`) and persistent multi-object tracking (`persist=True`) with spatial-temporal rule modules, visual snapshot capture, annotated video recording, runtime event logs, and local SQLite persistence.

## Table of Contents

1. [Project Overview & Core Capabilities](#project-overview--core-capabilities)
2. [System Architecture & Pipeline Flow](#system-architecture--pipeline-flow)
3. [Repository & Module Breakdown](#repository--module-breakdown)
4. [Configuration & Rule Logic (`config.py` & Event Modules)](#configuration--rule-logic-configpy--event-modules)
5. [Installation, Setup & Execution](#installation-setup--execution)
6. [Batch Processing & Dataset Evaluation](#batch-processing--dataset-evaluation)
7. [Outputs, Snapshots, Videos & Database Schema](#outputs-snapshots-videos--database-schema)
8. [Debugging, Troubleshooting & Limitations](#debugging-troubleshooting--limitations)
9. [Team, Supervision & References](#team-supervision--references)

## Project Overview & Core Capabilities

The surveillance prototype reads frames sequentially from a local video file, webcam, or batch dataset directory and runs a modular detection-tracking-analytics loop:

* **Line Crossing Counting (`counting.py` — `LineCounter`)**: Tracks target-class entities (configured via `PERSON_CLASS_ID`) across frames, checks crossings against a configured line boundary, increments `total_count`, and records count updates in SQLite.
* **Restricted-Zone Intrusion Monitoring (`restricted_zone.py` — `RestrictedZoneMonitor`)**: Evaluates whether tracked subjects (`PERSON_CLASS_ID`) enter or overlap a designated restricted region, overlays visual zone alerts, saves snapshots, and logs `restricted_zone` incidents.
* **Loitering Detection (`loitering.py` — `LoiteringDetector`)**: Tracks continuous dwell duration (`elapsed`) for tracked subjects and emits `loitering` alerts with elapsed time once dwell thresholds are surpassed.
* **Abandoned-Object Detection (`abandoned_object.py` — `AbandonedObjectDetector`)**: Monitors tracked objects over time for low displacement / stationary persistence and emits `abandoned_object` alerts when stationary time thresholds are reached.
* **Evidence & Metadata Recording (`snapshot.py`, `database.py`, `event_logger.py`, `main.py`)**: Saves timestamped `.jpg` snapshots, optionally writes annotated `.avi` result videos (`--save-video`), appends human-readable runtime logs to `surveillance_events.log`, and stores structured records in SQLite.

> **Important Scope Note:** Event classification in this prototype is **rule-based**—driven by bounding-box geometry, persistent track IDs, confidence cutoffs, movement tolerances, dwell durations, and clip lengths. It does **not** currently use a trained end-to-end semantic crime classifier, pose estimation model, browser dashboard, or outbound email/alert service.

## System Architecture & Pipeline Flow

Each processed frame flows through five logical stages:

```text
Input Source (Video File / Webcam / Batch Clips)
       │
       ▼
[1. Frame Acquisition] ──► OpenCV VideoCapture (reads frame, width, height, FPS)
       │
       ▼
[2. Detection & Tracking] ──► Ultralytics YOLO (yolo26n.pt) with persist=True
       │                       (produces bounding boxes, class IDs, confidences, track IDs)
       ▼
[3. Rule-Based Event Modules]
       ├── LineCounter             ──► Line crossings & total_count
       ├── RestrictedZoneMonitor ──► Restricted-zone overlap / intrusion
       ├── LoiteringDetector       ──► Prolonged dwell time tracking
       └── AbandonedObjectDetector ──► Stationary object persistence
       │
       ▼
[4. Visual Overlay & Recording] ──► Bounding boxes, IDs, alerts, optional .avi writers
       │
       ▼
[5. Evidence Persistence] ──► Timestamped .jpg snapshots + surveillance_events.log + SQLite DB
