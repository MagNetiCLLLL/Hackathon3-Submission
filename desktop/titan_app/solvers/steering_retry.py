"""Recover camera misses without mixing steering amplitudes or losing shot counts."""

from dataclasses import replace

import numpy as np

from titan_app.titan import Commands, MissingImageError
from titan_app.resources import wait_for_capacity


SCALES = (1., .75, .50, .25)


def _groups(steps, *, singles=False):
    """Keep opposite deflections together. Unsteered references are single exposures."""
    i = 0
    while i < len(steps):
        first = steps[i]
        if any(any(xy) for xy in first.commands.deflectors.values()):
            reverse = {name: (-x, -y) for name, (x, y) in first.commands.deflectors.items()}
            opposite = replace(first, sign=-1, commands=replace(first.commands, deflectors=reverse))
            if first.sign != 1 or i + 1 >= len(steps) or steps[i+1] != opposite:
                if not singles:
                    raise ValueError(f"Unpaired steering at step {i+1}.")
                yield i+1, [first], SCALES
                i += 1
                continue
            yield i+1, steps[i:i+2], SCALES
            i += 2
        else:
            yield i+1, [first], (1., 1.)
            i += 1


def _scaled(step, scale):
    if scale == 1.:
        return step
    coils = {n: (round(x * scale, 9), round(y * scale, 9))
             for n, (x, y) in step.commands.deflectors.items()}
    return replace(step, commands=replace(step.commands, deflectors=coils))


def _take(session, step, used):
    try:
        frame = session.acquire(step.commands)
    except MissingImageError:
        return None, "missing image"
    except ValueError as exc:
        # The in-process twin tries to fit an empty source-to-specimen ray map.
        if str(exc) != "zero-size array to reduction operation maximum which has no identity":
            raise
        return None, "empty ray map"
    if frame is None:
        return None, "missing image"
    if frame.commands != step.commands or frame.count != used + 1:
        raise RuntimeError("Unexpected camera setting or acquisition counter.")
    image = frame.shot.get("image")
    if image is None or not image.size or not image.any():
        return None, "empty image"
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        return None, "non-finite image"
    return frame, None


def _restore(session, commands, used, directions=None):
    if directions:
        for name, value in commands.lenses.items():
            if 0. < value < 2.:
                session.move_lens(name, 0. if directions[name] > 0 else 2.)
    session.apply_commands(commands)
    actual = Commands.from_state(session.column.state(), commands.exposure_ms, commands.binning)
    if actual != commands or session.refresh_counter().used != used:
        raise RuntimeError("Could not restore the previous column settings without an exposure.")


def _skip(scales, attempt, remaining, needed):
    return attempt == len(scales) - 1 or (remaining is not None and remaining < needed)


def capture(session, steps, previous, meta, progress, stop, save):
    """Commit a pair only after both signs succeed. Stop preserves a partial archive."""
    used = meta["start"]
    for first, group, scales in _groups(steps):
        last_good = previous
        for attempt, scale in enumerate(scales):
            pending = []
            # Never pause with only half of a steering pair committed.
            if not stop.is_set():
                wait_for_capacity(stop, progress)
            for j, item in enumerate(group):
                if stop.is_set():
                    yield from pending
                    raise InterruptedError("Acquisition stopped.")
                step = _scaled(item, scale)
                retry = f"  /  retry {attempt} at {scale:.0%}" if attempt else ""
                progress(first+j-1, len(steps), f"{meta['level']}  {step.group} / {step.mode}{retry}")
                frame, reason = _take(session, step, used + j)
                if reason:
                    break
                last_good = step.commands
                pending.append((step, frame))
            else:
                previous = last_good
                used = pending[-1][1].count
                yield from pending
                break

            after = session.refresh_counter()
            if after.used not in (used + j, used + j + 1):
                raise RuntimeError("Unexpected acquisition counter after a missing image.")
            # If the negative shot failed, its positive partner must also be retaken.
            # Reserve the cost of every later group before spending a retry.
            remaining = None if meta["limit"] is None else meta["limit"] - after.used
            skip = _skip(scales, attempt, remaining, len(steps) - first + 1)
            _restore(session, previous if skip else last_good, after.used)
            events = meta.setdefault("steering_retries", [])
            events.append(dict(first=first, failed=first+j, scale=scale, reason=reason,
                               before=used, after=after.used, skipped=skip))
            used = meta["acquisitions"] = after.used
            if skip:
                meta["planned"] -= len(group)
            save()
            if stop.is_set():
                raise InterruptedError("Acquisition stopped.")
            if skip:
                progress(first-1, len(steps), f"{meta['level']}  /  {reason}, skipping {step.group} / {step.mode}")
                break


def replay_steps(steps, meta):
    """Rebuild the exact retained plan and counter sequence from the failed attempts."""
    if (meta.get("version") != 3 or meta.get("reduced_c3")
            or not isinstance(meta["steering_retries"], list)
            or not all(isinstance(event, dict) for event in meta["steering_retries"])):
        raise ValueError("Invalid steering recovery plan.")
    events = iter(meta["steering_retries"])
    event = next(events, None)
    used, limit = meta["start"], meta["limit"]
    retained, counts = [], []
    for first, group, scales in _groups(steps):
        for attempt, scale in enumerate(scales):
            if event is None or event.get("first") != first:
                for item in group:
                    used += 1
                    retained.append(_scaled(item, scale))
                    counts.append(used)
                break
            failed, after = event.get("failed"), event.get("after")
            if (type(failed) is not int or not first <= failed < first + len(group)
                    or type(after) is not int or after - used not in (failed-first, failed-first+1)
                    or event.get("before") != used or event.get("scale") != scale
                    or event.get("reason") not in ("missing image", "empty ray map", "empty image", "non-finite image")):
                raise ValueError(f"Invalid steering retry at step {first}.")
            used = after
            remaining = None if limit is None else limit - used
            skip = _skip(scales, attempt, remaining, len(steps) - first + 1)
            if event.get("skipped") is not skip:
                raise ValueError(f"Inconsistent steering skip at step {first}.")
            event = next(events, None)
            if skip:
                break
    if (event is not None or used != meta["acquisitions"] or len(retained) != meta["planned"]
            or counts != [f.get("count") for f in meta["frames"]]):
        raise ValueError("Inconsistent steering retry history or camera counts.")
    return retained
