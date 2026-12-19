# Image Preprocessing & Inference Pipeline Benchmark

A self-contained Python benchmarking script that evaluates **sequential (`parallel_calls=1`, no prefetch)** vs. **pipelined (`tf.data.AUTOTUNE` + `prefetch`)** image loading, preprocessing, and inference in TensorFlow. It uses `MobileNetV2` (with ImageNet weights when available and an offline fallback CNN otherwise), logs wall-clock and per-batch latency, and exports a 3-panel comparison chart (`pipeline_evaluation.png`).

## Overview

Input bottlenecks often mask model execution costs during inference and evaluation. This script compares:

- **Sequential baseline:** Single-worker map (`parallel_calls=1`) with prefetch disabled (`use_prefetch=False`).
- **Pipelined mode:** Parallelized decoding/resizing (`num_parallel_calls=tf.data.AUTOTUNE`) with overlapped staging (`prefetch(buffer_size=tf.data.AUTOTUNE)`).
- **Runtime configuration:** Enables GPU memory growth when physical GPUs are detected; falls back cleanly to CPU.

## Project Structure

- `pipeline_benchmark.py` *(or your script filename)* — CLI entry point, synthetic/directory image loader, `tf.data` pipeline builder, `@tf.function(reduce_retracing=True)` inference runner, and Matplotlib chart generator.
- `pipeline_evaluation.png` — Generated 3-panel benchmark plot (initial elapsed time, average batch latency, and throughput in `img/s`).

## Requirements

- Python 3.10+
- `numpy`
- `matplotlib`
- `tensorflow`

Install dependencies:

```bash
pip install numpy matplotlib tensorflow
