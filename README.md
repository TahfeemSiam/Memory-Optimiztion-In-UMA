# Image Preprocessing & Inference Pipeline Benchmark

## Introduction

This project benchmarks how TensorFlow input-pipeline scheduling affects end-to-end image preprocessing and inference throughput. It compares a sequential baseline against a parallelized, prefetched pipeline using a `MobileNetV2` backbone (with an offline fallback CNN when weights are unavailable), records timing metrics, and exports a three-panel comparison chart.

## Overview

- **Sequential baseline:** Single-worker mapping with prefetching disabled.
- **Pipelined mode:** Parallel image decoding and resizing overlapped with `prefetch(buffer_size=tf.data.AUTOTUNE)`.
- **Runtime setup:** Enables GPU memory growth when GPUs are present and falls back to CPU otherwise.

## Project Structure

- Main benchmark script — CLI entry point, synthetic/directory image preparation, `tf.data` pipeline builder, `@tf.function(reduce_retracing=True)` inference loop, and plot generator.
- `pipeline_evaluation.png` — Saved three-panel chart comparing initial elapsed time, average batch latency, and throughput (`img/s`).

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`
- `tensorflow`

```bash
pip install numpy matplotlib tensorflow
