# First 900 frames of Big Buck Bunny 4K

`runs.txt`: one run each on 2026-12-09, Pi 4 at 1.5 GHz. The `sobel_video` lines are
the "No display" and "ssh -X, short run" columns of Table 6. These runs used the
older `sobel_video` that copied every frame (fixed in commit c1b5f8d).

The `sobel_player` lines come from an experimental pipelined player that we
dropped; its code is in the git history before it was removed (commit 74dabe2).
