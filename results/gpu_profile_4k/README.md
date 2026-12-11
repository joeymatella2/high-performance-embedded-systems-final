# GPU phase times and hardware counters

`./gpu_measure.sh OUTDIR 50` on the Pi 4: five runs of 50 frames at 3840x2160.
Tables are in `summary.md`; every raw counter is in `run_*.txt`.

- **Frame time differs from `results/final_4k` (160.6 ms).** That figure is the
  mean of a long run and includes the slow first frame (about 236 ms). The
  `ondemand` governor also lowers the mostly idle CPU to 600-900 MHz in long
  runs, which slows the upload and read-back. With the CPU at 1.5 GHz a frame
  takes about 148 ms. Use 160.6 ms when comparing versions.
- **Checks on the counters.** Grayscale reads 24.9 MB and writes 8.3 MB, exactly
  the input and gray image sizes. Instructions per batch of 16 invocations (68 and
  272) agree with the compiled shaders (67 and 262, `shaders.txt`).
- **Instruction slots used** assumes 8 QPUs that each take 4 clocks per 16-lane
  instruction, so the GPU can start 2 instructions per clock.
- **Not used:** the QPU idle and TMU-wait counters. They do not add up to the
  available QPU time, so they cannot show what the unused slots wait for.
- The grayscale shader is slower when it runs back to back, as in the counter
  pass (22.1M cycles, 44 ms) than in the phase timing (38.4 ms). Cause not found.
  Bandwidth and slots are computed from the counter pass's own cycles.
