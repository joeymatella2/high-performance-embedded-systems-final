# Skipping the unneeded cv::resize copy in sobel_video

`video.cpp` called `cv::resize(frame, input, 3840x2160)` on every frame. The
video is already that size, so the call only copied 25 MB. "new" passes the
decoded frame straight to the processor.

Pi 4 at 1.5 GHz, `--version fused --threads 4 --max-frames 300 --fullscreen`,
on the Pi's virtual 1920x1080 desktop (no monitor attached), old and new
alternating. Values are end_to_end_fps.

| Run | old | new |
|---|---|---|
| 1 | 8.577 | 9.434 |
| 2 | 8.534 | 9.454 |
| 3 | 8.609 | 9.434 |
| 4 | 8.521 | 9.383 |
| 5 | 8.562 | 9.445 |
| Median | 8.562 | 9.434 |

No display, 400 frames, one run each: 12.837 old, 15.084 new.

Last-frame checksums were identical for old and new: fused at 4K (300 and 400
frames), fused at 1280x720 (resize still used), and gpu at 4K (60 frames).

results/video_sshx_fused was measured with the old code.
