# Image Preprocessing & Inference Pipeline Benchmark

## Introduction

This project benchmarks how TensorFlow input-pipeline scheduling shapes end-to-end image preprocessing and inference performance. In real-world computer vision workloads, slow disk reads, image decoding, resizing, and host-to-device transfers can starve accelerators and hide true inference costs. To isolate those bottlenecks, the script runs a controlled A/B comparison between a sequential baseline and a parallelized, prefetched `tf.data` pipeline using a frozen `MobileNetV2` feature extractor (with an automatic offline fallback CNN when pretrained weights cannot be downloaded). It records wall-clock runtime, per-batch latency, and throughput, then exports a three-panel summary chart for side-by-side reporting.

## Overview

- **Sequential baseline:** Executes `tf.data` mapping with a single worker (`num_parallel_calls=1`) and disables prefetching (`use_prefetch=False`), forcing each batch to finish I/O, decoding, resizing, and normalization before the next batch begins.
- **Pipelined mode:** Parallelizes image decoding, bilinear resizing, and float32 normalization across worker threads (`num_parallel_calls=tf.data.AUTOTUNE`) while overlapping staging and execution via `prefetch(buffer_size=tf.data.AUTOTUNE)` to keep compute units busy.
- **Runtime setup:** Detects available physical GPUs and enables dynamic memory growth so TensorFlow does not pre-allocate all VRAM upfront; if no GPU is detected, it falls back cleanly to CPU execution while reporting the active backend and TensorFlow version.

## Project Structure

- **Main benchmark script** — Houses CLI argument parsing, temporary synthetic PNG generation or local image-folder discovery (`.png`, `.jpg`, `.jpeg`, `.bmp`), the `tf.data` pipeline builder, model construction with fallback handling, a `@tf.function(reduce_retracing=True)` inference step with warmup and `.numpy()` synchronization, metric aggregation, and Matplotlib chart generation.
- **`pipeline_evaluation.png`** — A three-panel comparison figure saved at 300 DPI showing initial elapsed wall-clock time (`ms`), average batch latency (`ms`), and sustained throughput (`img/s`) across both modes.

## Results
<p align="center">
  <img src="pipeline_evaluation.png" alt="Three-panel benchmark comparison of sequential vs. pipelined TensorFlow input modes" width="800" />
</p>

## Requirements

- **Python 3.10+** — Required for modern type annotations and runtime compatibility.
- **`numpy`** — Used for synthetic array generation, numerical summaries, and output checksum verification.
- **`matplotlib`** — Renders and saves the three-panel benchmark comparison figure.
- **`tensorflow`** — Provides `tf.data` pipelines, image codecs, `Keras` models (`MobileNetV2` and fallback CNN), graph compilation, and GPU runtime controls.

```bash
pip install numpy matplotlib tensorflow
