# Distributed Processing Benchmark

A university team project exploring how sequential, multi-core and distributed execution affect algorithm performance. The project focuses on K-Means clustering and Monte Carlo simulation, with a shared framework for workload configuration, monitoring, benchmarking and results visualization.

**Course:** Distributed Processing · Faculty of Computers and Data Science, Alexandria University · 2026

## Objectives

- Implement computational workloads and compare their execution modes.
- Evaluate the effect of dataset size, worker count and chunk size on runtime and scalability.
- Check result consistency across implementations rather than assuming parallel execution is always faster.
- Monitor execution and make performance trade-offs interpretable through charts.

## Algorithms and execution modes

| Algorithm | Purpose |
| --- | --- |
| K-Means clustering | Assign points to the nearest centroids and iteratively update cluster centers. The NumPy implementation computes partial cluster sums and counts, then combines them to update centroids. |
| Monte Carlo portfolio simulation | Generate random market scenarios and estimate portfolio-return and risk statistics. Independent chunks can be simulated in parallel using reproducible random streams. |

The project is designed to support three execution modes:

| Mode | Execution approach |
| --- | --- |
| Sequential | Execute the workload in the main process as the reference implementation. |
| Multi-core | Divide work into chunks and process them using Python multiprocessing. |
| Distributed | Schedule chunks on Dask Distributed workers and aggregate their results. |

## Architecture

The diagram shows the intended team-level workflow; the exact interfaces and entry point will be documented against the final integrated source code.

```mermaid
flowchart TD
    A["Experiment configuration"] --> B["Dataset / workload generation"]
    B --> C["Algorithm and execution mode"]
    C --> D["Sequential"]
    C --> E["Multi-core: multiprocessing"]
    C --> F["Distributed: Dask"]
    D --> G["Aggregate results"]
    E --> G
    F --> G
    D --> H["Task and resource monitoring"]
    E --> H
    F --> H
    G --> I["Correctness validation"]
    H --> J["Results store"]
    I --> J
    J --> K["Benchmark charts and CSV export"]
```

## My contributions

**Joumana Mahmoud Farghaly — K-Means implementation and performance analysis (Tasks 2 and 5)**

- Implemented K-Means from scratch using NumPy, with sequential and multi-core execution.
- Developed chunk-based distance calculations, partial cluster sums and counts, centroid aggregation, convergence checks and reproducible initialization.
- Added correctness checks against scikit-learn and compared sequential and multi-core results.
- Worked on monitoring, benchmark visualization and persistent experiment results for the team project.
- Analyzed execution time, speedup, efficiency, chunk-size sensitivity and worker utilization.

Monte Carlo implementation, Dask integration, dataset generation and other integration work were shared team responsibilities.

## Performance evaluation

The benchmark uses the sequential implementation as the reference.

| Metric | Definition |
| --- | --- |
| Execution time | Elapsed time for an experiment. |
| Speedup | Sequential runtime divided by the runtime of the parallel configuration. |
| Efficiency | Speedup divided by number of workers. |
| Chunk-size sensitivity | Change in elapsed time as chunk size varies. |
| Worker utilization | How much of the observed execution window workers spend handling tasks. |
| Correctness | Agreement of algorithm outputs or quality metrics across execution modes. |

### Preliminary K-Means benchmarks

> These are development-stage K-Means results from December 2026, not the final integrated comparison. They include sequential and multi-core runs only.

#### Execution time

![Preliminary K-Means execution time](docs/charts/kmeans-execution-time.webp)

Sequential execution was faster in the displayed tests on 20,000 and 200,000 items. Process creation, task dispatch and inter-process communication are possible contributors to the multi-core overhead.

#### Speedup and efficiency

![Preliminary K-Means speedup and efficiency](docs/charts/kmeans-speedup-efficiency.webp)

The measured multi-core speedup remains below 1 and efficiency is well below the ideal reference. This illustrates why workload size, overhead and scheduling must be considered before parallelizing an algorithm.

#### Chunk-size impact

![Preliminary K-Means chunk size experiment](docs/charts/kmeans-chunk-size.webp)

For the displayed 200,000-item workload, a chunk size around 10,000 produced the lowest observed execution time among the tested sizes. This is a result for this configuration, not a universal optimum.

#### Worker timeline

![Preliminary K-Means worker timeline](docs/charts/kmeans-worker-timeline.webp)

The early two-worker timeline reports low utilization. This is useful as a diagnostic for idle time or insufficient work distribution; it is not evidence of final distributed performance.

### Final benchmark comparison

The final evaluation should compare both algorithms across sequential, multi-core and Dask modes, use consistent workload configurations and report repeated runs. Final CSV results, hardware/software details, and fault-tolerance evidence will be added once the integrated project and experiment outputs are available.

## Technologies

- Python and NumPy
- Python multiprocessing
- Dask Distributed (team execution framework)
- scikit-learn (K-Means correctness reference)
- pandas and Matplotlib (results processing and visualization)

## Repository setup

This documentation is a starter for the project repository. The integrated source code and its dependency file must be added before the project can be run. Installation and launch commands will be finalized against the actual repository.

## Team and academic context

Developed as a collaborative Distributed Processing course project at Alexandria University. This portfolio repository should credit all team members and include their approved contributions before public release.

**Portfolio:** [Joumana Mahmoud Farghaly on GitHub](https://github.com/joumanamahmoud6)
