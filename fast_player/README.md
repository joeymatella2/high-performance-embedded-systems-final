# Fast video player (experiment, not the main version)

The main project plays the video with `sobel_video`: plain OpenCV decoding and
an OpenCV window over `ssh -X`. This folder keeps a faster, more complex design.

- `player.cpp`: `sobel_player`. Decodes with FFmpeg on its own thread while a
  worker pool runs Sobel on the previous frame.
- `yuv_fused.cpp`: decoded YUV to gray to Sobel with NEON, without writing a BGR
  image. Bit-exact with OpenCV's conversion (`test_yuv_fused`).
- `net_display.cpp`, `viewer.cpp`: send a 1080p copy over TCP to `sobel_viewer`
  on a laptop, which confirms each drawn frame. No encryption or password: use
  it only on a private cable.
- `kms_display.cpp`: draws directly on an HDMI monitor. Never tested.
- `sobel_video_checksums.patch`: adds `--checksums FILE` to `../video.cpp`, used
  to compare every output frame of the two programs.

| Pi 4, 1.5 GHz, one run each | FPS |
|---|---|
| Full video, no display | 26.3 |
| Full video, processed at 4K, shown at 1080p on a laptop | 22.4 |
| First 900 frames on the laptop: `sobel_player` / `sobel_video` over `ssh -X` | 22.8 / 5.6 |

On the Pi, in this folder:

    make sobel_player
    ./sobel_player --display net --listen 10.20.30.2:5600 --input ../../video/bbb_sunflower_2160p_60fps_normal.mp4

On the laptop, in this folder:

    ./sobel_viewer 10.20.30.2
