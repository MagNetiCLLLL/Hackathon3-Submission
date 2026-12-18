"""L3 camera retries, including the approach direction of each magnetic lens."""

from pathlib import Path
import tempfile

from titan_app.resources import wait_for_capacity
from titan_app.solvers.steering_retry import SCALES, _groups, _restore, _scaled, _skip, _take
from titan_app.titan import Commands, MissingImageError, lens_directions


def _checkpoint(session, commands):
    history = getattr(session, "lens_history", None)
    return commands, len(history) if isinstance(history, list) else 0


def _rollback(session, checkpoint, used):
    commands, end = checkpoint
    history = getattr(session, "lens_history", None)
    directions = lens_directions(commands.lenses, history[:end]) if isinstance(history, list) else None
    _restore(session, commands, used, directions)


def capture_block(camera, steps, block):
    """Keep a sign pair atomic. A later approach starts at the proven drive."""
    session, m = camera.s, camera.m
    previous = _checkpoint(session, Commands.from_state(session.column.state()))
    temp = Path(tempfile.gettempdir()) / "tem_twin_column"
    for local, group, scales in _groups(steps, singles=True):
        first = block["first"] + local - 1
        item = group[0]
        cmd = item.commands
        key = (item.group, item.mode, tuple(sorted(cmd.lenses.items())), tuple(sorted(cmd.deflectors.items())))
        if item.branch > 0:
            camera.reduced.pop(key, None)
        source = camera.reduced.get(key) if item.branch < 0 else None
        if source:
            scales = scales[scales.index(source[1]):]
        last_good = previous
        for attempt, scale in enumerate(scales):
            pending = []
            used = m["acquisitions"]
            if camera.stop is not None and camera.stop.is_set():
                raise InterruptedError("Acquisition stopped.")
            wait_for_capacity(camera.stop, camera.progress, reserve=256 * 1024**2)
            existing = set(temp.glob("column_*.npy")) if not hasattr(camera, "cleanup") else None
            for j, original in enumerate(group):
                if camera.stop is not None and camera.stop.is_set():
                    yield from pending
                    raise InterruptedError("Acquisition stopped.")
                step = _scaled(original, scale)
                if camera.progress:
                    note = f"  /  retry {attempt} at {scale:.0%}" if attempt else ""
                    camera.progress(len(m["frames"]) + j, m["planned"],
                                    f"L3  /  {block['name']}  /  {step.group}  /  {step.mode}{note}")
                # Steering polarity is independent of the magnetic approach. Re-drive
                # both partners, including every retry. An off reference stays at 0.
                session.counter.require(1)
                approach = step.branch or 1
                session.normalise_lenses(step.commands.lenses, approach)
                frame, reason = _take(session, step, used + j - camera.offset)
                if reason:
                    break
                last_good = _checkpoint(session, step.commands)
                fields = dict(plan_index=first+j) if m.get("steering_retries") else {}
                fields["normalisation"] = approach
                if scale != 1.:
                    fields["drive_scale"] = scale
                if source:
                    fields["scale_from"] = source[0]
                pending.append((step, frame, fields, existing))
            else:
                if item.branch > 0 and scale != 1.:
                    camera.reduced[key] = first, scale
                previous = last_good
                yield from pending
                break

            after = session.refresh_counter().used + camera.offset
            if after - used not in (j, j+1):
                raise RuntimeError("Unexpected acquisition counter after a missing image.")
            needed = len(steps) - local + 1 + camera.reserve
            remaining = None if m["limit"] is None else m["limit"] - after
            skip = _skip(scales, attempt, remaining, needed)
            _rollback(session, previous if skip else last_good, after - camera.offset)
            if m.get("schedule_sha256"):
                raise MissingImageError("Cannot change a fixed comparison schedule after a missing image.")
            event = dict(first=first, failed=first+j, group=item.group, size=len(group), scale=scale,
                         reason=reason, before=used, after=after, skipped=skip, needed=needed,
                         steered=scales != (1., 1.))
            if source:
                event["scale_from"] = source[0]
            m.setdefault("steering_retries", []).append(event)
            m["acquisitions"] = after
            if skip:
                block["count"] -= len(group)
                m["planned"] -= len(group)
                if item.mode == "sample_out" and m.get("auto_exposure"):
                    m["reference_rate"] = None
            camera.save()
            if camera.stop is not None and camera.stop.is_set():
                raise InterruptedError("Acquisition stopped.")
            if skip:
                if camera.progress:
                    camera.progress(len(m["frames"]), m["planned"], f"L3  /  {reason}, skipping {item.group}")
                break


def validate_history(meta):
    """Account for every paid attempt, including discarded positive partners."""
    events = meta["steering_retries"]
    if (meta.get("version") not in (3, 4) or not isinstance(events, list)
            or not all(isinstance(e, dict) for e in events)):
        raise ValueError("Invalid L3 retry history.")
    frames = meta["frames"]
    used, first, pos, k = meta["start"], 1, 0, 0
    retained = {}
    while pos < len(frames) or k < len(events):
        event = events[k] if k < len(events) else None
        retry = event is not None and event.get("first") == first
        if not retry and pos == len(frames):
            raise ValueError("Out-of-order L3 retry.")
        record = event if retry else frames[pos]
        source = record.get("scale_from")
        start = 1.
        if source is not None:
            ref = retained.get(source) if type(source) is int else None
            if (not ref or ref["branch"] != 1 or ref["group"] != record["group"]
                    or ref.get("drive_scale") not in SCALES[1:]):
                raise ValueError("Invalid hysteresis retry reference.")
            start = ref["drive_scale"]
        scale, size, skip = start, 1, False
        if retry:
            size = event.get("size")
            if type(size) is not int or size not in (1, 2) or type(event.get("steered")) is not bool:
                raise ValueError("Invalid L3 retry size.")
            scales = SCALES[SCALES.index(start):] if event["steered"] else (1., 1.)
            for attempt, scale in enumerate(scales):
                if k == len(events) or events[k].get("first") != first:
                    break
                e = events[k]
                failed, after, needed = e.get("failed"), e.get("after"), e.get("needed")
                if (type(failed) is not int or not first <= failed < first + size
                        or type(after) is not int or after - used not in (failed-first, failed-first+1)
                        or type(needed) is not int or needed < size or needed != event["needed"] or e.get("before") != used
                        or e.get("scale") != scale or e.get("size") != size or e.get("scale_from") != source
                        or e.get("group") != record.get("group") or e.get("steered") != event["steered"]
                        or e.get("reason") not in ("empty ray map", "empty image", "missing image", "non-finite image")):
                    raise ValueError(f"Invalid L3 retry at step {first}.")
                used, k = after, k + 1
                remaining = None if meta["limit"] is None else meta["limit"] - used
                skip = _skip(scales, attempt, remaining, needed)
                if e.get("skipped") is not skip:
                    raise ValueError(f"Inconsistent L3 skip at step {first}.")
                if skip:
                    break
        if not skip:
            for j in range(size):
                if pos >= len(frames):
                    raise ValueError("Missing L3 retry partner.")
                frame = frames[pos]
                used, pos = used + 1, pos + 1
                if (frame.get("plan_index", pos) != first+j or frame["count"] != used
                        or frame.get("drive_scale", 1.) != scale or frame.get("scale_from") != source
                        or frame.get("group") != record.get("group") or source and frame["branch"] != -1):
                    raise ValueError(f"Invalid recovered L3 frame at step {first+j}.")
                retained[first+j] = frame
        first += size
    if used != meta["acquisitions"] or first - 1 != meta.get("requested"):
        raise ValueError("Inconsistent L3 retry totals.")
