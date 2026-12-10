Full video, processed at 4K and displayed at 1919x1079 on a laptop (sobel_viewer).

Use end_to_end_fps in player.txt (Pi clock). viewer_fps in viewer.txt is about
8% too high: the laptop's WSL clock was running slow. Checked afterwards: the Pi
and Windows clocks both counted 63.58 s while WSL's counted 60.00 s. viewer.cpp
has since been changed to use CLOCK_MONOTONIC_RAW.
