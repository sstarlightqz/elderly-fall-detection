# Why the on-screen "FALL DETECTED" indicator now holds for 6 seconds

## The problem

`Decision_Alert_Module.process()` returns a `FallEvent` only on the single
processed frame where a NEW alert is raised -- by design, it then stays
silent for `alert_cooldown_sec` (20s) to avoid spamming duplicate alerts for
the same fall. `main.py`'s display loop drew the "!!! FALL DETECTED !!!"
overlay only `if event:`, i.e. only on that one frame.

At the default `target_sample_hz = 9.0`, one processed frame is on screen
for roughly 1/9 of a second -- to a person watching the live feed, the
alert overlay was easy to miss entirely, even though the underlying
detection, snapshot, database log and LINE notification all fired
correctly. This was a **display-only** bug: the detection logic itself
was never the problem.

## The fix

`Decision_Alert_Module` now tracks a separate `_alert_display_until`
timestamp, set whenever a new alert fires:

- `alert_active(t)` returns `True` for `alert.display_hold_sec` (config.yaml,
  default 6.0s) after the alert fired -- independent of the 20s alert
  *cooldown* used to suppress duplicate events. `main.py` now draws the
  overlay (plus a red border around the whole frame for visibility) based
  on `decision.alert_active(t_now)` every frame, not on `event`.
- If the tracked person is seen clearly back upright before the hold
  expires (`bbar` drops below `bbar_threshold * 0.6`), the indicator is
  cleared immediately instead of waiting out the full 6 seconds -- so a
  caregiver glancing at the screen never wonders whether an alert still
  showing is stale.

Verified with a standalone test of `DecisionAlertModule` (synthetic
analysis results, no camera needed): the indicator stays active for the
full hold window, survives calls that land inside the alert cooldown
(no duplicate DB/LINE events, indicator still shown), and clears the
instant a "stood back up" frame is seen.

This only changes what's drawn on screen. Detection logic, the alert
cooldown, the database log, snapshot capture and the LINE notification are
all unchanged.
