# Image Preprocessing & Inference Pipeline Benchmark

## Introduction

This project benchmarks how TensorFlow input-pipeline scheduling shapes end-to-end image preprocessing and inference performance. In real-world computer vision workloads, slow disk reads, image decoding, resizing, and host-to-device transfers can starve accelerators and hide true inference costs. To isolate those bottlenecks, the script runs a controlled A/B comparison between a sequential baseline and a parallelized, prefetched `tf.data` pipeline using a frozen `MobileNetV2` feature extractor (with an automatic offline fallback CNN when pretrained weights cannot be downloaded). It records wall-clock runtime, per-batch latency, and throughput, then exports a three-panel summary chart for side-by-side reporting.

## Overview

- **Sequential baseline:** Executes `tf.data` mapping with a single worker (`num_parallel_calls=1`) and disables prefetching (`use_prefetch=False`), forcing each batch to finish I/O, decoding, resizing, and normalization before the next batch begins.
- **Pipelined mode:** Parallelizes image decoding, bilinear resizing, and float32 normalization across worker threads (`num_parallel_calls=tf.data.AUTOTUNE`) while overlapping staging and execution via `prefetch(buffer_size=tf.data.AUTOTUNE)` to keep compute units busy.
- **Runtime setup:** Detects available physical GPUs and enables dynamic memory growth so TensorFlow does not pre-allocate all VRAM upfront; if no GPU is detected, it falls back cleanly to CPU execution while reporting the active backend and TensorFlow version.

## System Details

This system doesn’t need any special Linux-type memory utilization tool like `libumsh` – it just uses TensorFlow, which allows us to have a cross-platform testing advantage and is able to simulate and optimize memory usage.

- **Runtime & Device Setup:** The script looks to see if there’s a GPU and gets TF to grow its memory (renting out more space as required rather than locking up the whole room). If there isn’t one, then it defaults to the CPU. The quiet logs and args parsing mean that it doesn’t crash when used in a terminal or Google Colab.

- **Data Sourcing & Temporary Storage:** The system can take an external image directory (`png`, `jpg`, `jpeg`, `bmp`) or make PNG images within a `TemporaryDirectory`. All data is then decoded (with `expand_animations=False`), bilinearly interpolated to a certain size, normalized to `float32` `[0,1]`, and then batched (with `drop_remainder=True`) to give a consistent tensor shape.

- **Sequential vs. Pipelined Modes:** For **sequential**, the worker waits for the model to finish before moving onto the next batch (like cooking, plating, and then serving). For **pipelined**, the background workers will decode and buffer up the next batch (i.e., `AUTOTUNE` + `prefetch`) whilst the model works on the current one – mimicking what `libumsh` would do.

- **Model Architecture:** Inference is done on a frozen `MobileNetV2` backbone (ImageNet weights + avg pooling) -> 10-class softmax. Should the weights not be available (restricted environment, etc.), an auto-fallback CNN (`Conv2D` with `strides=2` -> `GlobalAveragePooling2D` -> `Dense`) is used.

- **Metrics & Visual Report:** Finally, the script prints out the total time taken, the average batch time, and images per sec. Also, it outputs a 3-paneled bar chart to allow for some quick visual comparisons.

<p align="center">
  <img src="workflow.png" alt="Three-panel benchmark comparison of sequential vs. pipelined TensorFlow input modes" width="800" />
</p>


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
