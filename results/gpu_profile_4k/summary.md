Runs: 5, checksums agree: True (16537703697957912779), other GPU jobs: 0

| Measurement | Median ms | Range | Share of phases |
|---|---|---|---|
| Upload (CPU to GPU) | 10.51 | 9.40-13.36 | 7% |
| Grayscale shader | 38.41 | 38.41-42.52 | 26% |
| Sobel shader | 85.73 | 85.72-86.80 | 57% |
| Read-back (GPU to CPU) | 14.57 | 14.41-18.58 | 10% |
| Whole frame, median | 148.68 | 147.66-149.34 |  |
| Whole frame, mean | 150.92 | 149.09-151.55 |  |
| GPU compute queue busy | 124.72 | 124.21-124.80 |  |

| Per frame | Grayscale shader | Sobel shader |
|---|---|---|
| GPU cycles | 22.1M | 43.8M |
| Compute active | 99.5% | 99.7% |
| QPU instructions | 8.8M | 35.2M |
| QPU instruction slots used | 20% | 40% |
| Buffer loads and stores (TMU) | 8.3M | 20.7M |
| Read from RAM | 24.9 MB | 8.3 MB |
| Written to RAM | 8.3 MB | 8.3 MB |
| RAM bandwidth used | 0.75 GB/s | 0.19 GB/s |
