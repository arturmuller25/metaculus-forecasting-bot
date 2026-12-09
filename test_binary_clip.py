"""
The publish band for binaries (2026-12-10): calibration.apply_platt clips to
2% to 98%, with or without a transform, and BINARY_CLIP moves it.

    uv run python test_binary_clip.py
"""
import importlib
import os

os.environ.pop("BINARY_CLIP", None)
import calibration as cal  # noqa: E402

assert (cal.PUBLISH_FLOOR, cal.PUBLISH_CEIL) == (0.02, 0.98)
# The 1.1 extremize would take a 2% to about 1.4%; the band holds it at 2%.
assert cal.apply_platt(0.02, 1.1, 0.0) == 0.02
assert cal.apply_platt(0.98, 1.1, 0.0) == 0.98
assert cal.apply_platt(0.01, 1.0, 0.0) == 0.02 and cal.apply_platt(0.995, 1.0, 0.0) == 0.98
# Inside the band nothing changes but the transform.
assert cal.apply_platt(0.3, 1.0, 0.0) == 0.3
assert abs(cal.apply_platt(0.8, 1.1, 0.0) - 1 / (1 + 4 ** -1.1)) < 1e-12
# Fitting keeps its own 1% floor.
assert (cal.FLOOR, cal.CEIL) == (0.01, 0.99)

os.environ["BINARY_CLIP"] = "0.01"
importlib.reload(cal)
assert cal.apply_platt(0.005, 1.0, 0.0) == 0.01 and cal.PUBLISH_CEIL == 0.99
os.environ.pop("BINARY_CLIP")
importlib.reload(cal)

# The bot sends every binary aggregate through apply_platt, with or without
# a transform, so the band holds when CALIBRATION_A is back to 1.
src = open("bot.py", encoding="utf-8").read()
assert "if isinstance(aggregate, float):\n" in src and "apply_platt(aggregate, self._cal_a, self._cal_b)" in src
print("All checks passed")
