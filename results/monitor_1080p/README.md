# Displayed video on a real monitor

`./monitor_test.sh VERSION FRAMES` at commit c1b5f8d, Pi 4 at 1.5 GHz, 1920x1080
60 Hz HDMI monitor, fullscreen. Every frame is decoded and processed at
3840x2160; the desktop scales the result to fit the screen.

| Folder | Version | Threads | Frames | Seconds | End-to-end FPS | Sobel ms/frame | Highest temp |
|---|---|---|---|---|---|---|---|
| fused_2 | fused | 4 | 4000 | 468.7 | **8.535** | 15.372 | 75.4 C |
| fused_1 | fused | 4 | 100 | 11.6 | 8.594 | 14.135 | 62.3 C |
| gpu_2 | gpu | 1 | 1000 | 254.4 | 3.931 | 158.825 | 65.2 C |
| gpu_1 | gpu | 1 | 100 | 26.1 | 3.826 | 160.542 | 60.8 C |

fused_2 is the main result: it runs longer than 5 minutes. One run each.
gpu_2 is under 5 minutes.

`throttled=0x0` in every sample. fused_1 and gpu_1 have the same last-frame
checksum (frame 100), so both versions gave the same output.
