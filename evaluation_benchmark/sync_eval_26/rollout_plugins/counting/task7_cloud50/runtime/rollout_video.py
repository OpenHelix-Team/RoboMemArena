"""Streaming artifact sink for pre-action VLA RGB; no policy/env/scoring API.

Pass pinned absolute campaign ffmpeg/ffprobe paths. The caller supplies already
processed 256x256 RGB, including during initial_wait (no default policy prompt).
Use as a context manager or abort() if the surrounding rollout fails. Unicode
is escaped in the bounded overlay; frames.jsonl preserves every raw string.
"""
import hashlib
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
import select
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SHAPE = (256, 256, 3)
HEIGHT, FPS = 336, 10


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _lines(draw, text, font, limit):
    text = " ".join(text.encode("ascii", "backslashreplace").decode("ascii").split())
    lines, line = [], ""
    for char in text:
        if draw.textlength(line + char, font=font) > 248:
            lines.append(line)
            line = ""
            if len(lines) == limit:
                while draw.textlength(lines[-1] + "...", font=font) > 248:
                    lines[-1] = lines[-1][:-1]
                lines[-1] += "..."
                return lines
        line += char
    return lines + [line]


def annotated_frame(frame, step, prompt, mode):
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != SHAPE:
        raise ValueError("Expected finite 256x256 HWC uint8 RGB, without resizing")
    band = Image.new("RGB", (256, 80), "black")
    draw, font = ImageDraw.Draw(band), ImageFont.load_default()
    header = _lines(draw, f"step {step} {mode}", font, 1)
    lines = header + _lines(draw, "VLM: " + prompt, font, 5)
    for index, line in enumerate(lines):
        draw.text((4, 3 + index * 12), line, font=font, fill="white")
    result = np.empty((HEIGHT, 256, 3), dtype=np.uint8)
    result[:256] = frame
    result[256:] = np.asarray(band)
    return result


class VideoPair:
    def __init__(self, outdir, *, ffmpeg, ffprobe, size=(256, 256), fps=10, timeout=30):
        if tuple(size) != (256, 256) or type(fps) is not int or fps != FPS:
            raise ValueError("Frozen video source dimensions/fps must be 256x256 at 10fps")
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected a positive encoder timeout")
        for path in (ffmpeg, ffprobe):
            if not Path(path).is_absolute() or not Path(path).is_file() or not os.access(path, os.X_OK):
                raise ValueError("Pass pinned absolute executable ffmpeg/ffprobe paths, never PATH names")
        self.ffmpeg, self.ffprobe, self.timeout = str(ffmpeg), str(ffprobe), timeout
        self.root = Path(outdir).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.frames, self.closed, self.encoders = 0, False, []
        self.trace = None
        try:
            self.trace = (self.root / "frames.jsonl").open("x", encoding="utf-8")
            for name in ("main", "wrist"):
                path = self.root / (name + ".mp4")
                log = (self.root / (name + ".ffmpeg.log")).open("xb")
                command = [self.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                           "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "256x336",
                           "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
                           "-threads", "1", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", "-f", "mp4", "-n", str(path)]
                entry = dict(name=name, path=path, log=log, command=command, process=None)
                self.encoders.append(entry)
                child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=log, bufsize=0)
                entry["process"] = child
                os.set_blocking(child.stdin.fileno(), False)
        except BaseException as exc:
            self.abort(str(exc))
            raise

    def _write(self, entry, pixels):
        child, data = entry["process"], memoryview(pixels.tobytes())
        deadline = time.monotonic() + self.timeout
        while data:
            if child.poll() is not None:
                raise RuntimeError(f"{entry['name']} encoder exited early: {child.returncode}")
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [child.stdin], [], remaining)[1]:
                raise TimeoutError(f"{entry['name']} encoder input stalled")
            try:
                written = os.write(child.stdin.fileno(), data)
            except BlockingIOError:
                continue
            if not written:
                raise BrokenPipeError("Encoder accepted no frame data")
            data = data[written:]

    def write(self, main, wrist, step, prompt, mode):
        if self.closed:
            raise RuntimeError("Video sink is already closed")
        try:
            if type(step) is not int or step != self.frames:
                raise ValueError("Expected contiguous zero-based pre-action steps")
            if not isinstance(prompt, str) or not isinstance(mode, str) or not mode.strip():
                raise ValueError("Expected raw prompt (possibly empty) and mode strings")
            pixels = [annotated_frame(frame, step, prompt, mode) for frame in (main, wrist)]
            for entry, frame in zip(self.encoders, pixels):
                self._write(entry, frame)
            self.trace.write(json.dumps(dict(step=step, mode=mode, accepted_raw_vlm_prompt=prompt)) + "\n")
            self.trace.flush()
            self.frames += 1
        except BaseException as exc:
            self.abort(str(exc))
            raise

    def _close_handles(self):
        with ExitStack() as handles:
            if self.trace is not None:
                handles.callback(self.trace.close)
            for entry in self.encoders:
                handles.callback(entry["log"].close)

    def _status(self, state, error=None, videos=None, cleanup_errors=()):
        result = dict(status=state, frames=self.frames, source_shape=list(SHAPE),
                      encoded_shape=[HEIGHT, 256, 3], fps=FPS, error=error,
                      raw_prompt_trace=str(self.root / "frames.jsonl"), cleanup_errors=list(cleanup_errors),
                      overlay_unicode="ascii_backslashreplace", videos=videos or {},
                      children=[dict(name=e["name"], command=e["command"],
                                     pid=e["process"].pid if e["process"] else None,
                                     returncode=e["process"].returncode if e["process"] else None,
                                     log=str(e["log"].name)) for e in self.encoders])
        with (self.root / "video_status.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return result

    def abort(self, error="Surrounding rollout failed"):
        if self.closed:
            return
        self.closed = True
        cleanup_errors = []
        try:
            for entry in self.encoders:
                child = entry["process"]
                if child is None:
                    continue
                try:
                    if child.stdin is not None:
                        child.stdin.close()
                    if child.poll() is None:
                        try:
                            child.terminate()
                        except ProcessLookupError:
                            pass
                    try:
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            child.kill()
                        except ProcessLookupError:
                            pass
                        child.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    cleanup_errors.append(f"{entry['name']}: {exc}")
            self._status("failed", error=error, cleanup_errors=cleanup_errors)
        finally:
            self._close_handles()
        if cleanup_errors:
            raise RuntimeError(f"Video child cleanup failed: {cleanup_errors}")

    def close(self, expected_frames=2500):
        if self.closed:
            raise RuntimeError("Video sink is already closed")
        try:
            if type(expected_frames) is not int or expected_frames < 1 or self.frames != expected_frames:
                raise ValueError("Video frame count does not match the expected control horizon")
            for entry in self.encoders:
                entry["process"].stdin.close()
            for entry in self.encoders:
                if entry["process"].wait(timeout=self.timeout) != 0:
                    raise RuntimeError(f"{entry['name']} encoder failed; inspect its preserved log")
            videos = {}
            for entry in self.encoders:
                probe = subprocess.run([self.ffprobe, "-v", "error", "-count_frames", "-show_entries",
                    "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames", "-of", "json",
                    str(entry["path"])], stdout=subprocess.PIPE, stderr=entry["log"], check=True, timeout=self.timeout)
                with (self.root / (entry["name"] + ".ffprobe.json")).open("xb") as stream:
                    stream.write(probe.stdout)
                streams = json.loads(probe.stdout)["streams"]
                if (len(streams) != 1 or streams[0].get("codec_name") != "h264"
                        or streams[0].get("pix_fmt") != "yuv420p" or streams[0].get("width") != 256
                        or streams[0].get("height") != HEIGHT or streams[0].get("avg_frame_rate") != "10/1"
                        or int(streams[0].get("nb_read_frames", -1)) != expected_frames):
                    raise RuntimeError("Encoded video failed codec/dimensions/fps/frame-count verification")
                videos[entry["name"]] = dict(path=str(entry["path"]), sha256=_sha(entry["path"]), stream=streams[0])
            self._close_handles()
            result = self._status("complete", videos=videos)
            self.closed = True
            return result
        except BaseException as exc:
            self.abort(str(exc))
            raise
        finally:
            self._close_handles()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self.abort(str(value))
        elif not self.closed:
            self.close()
