"""H.264 re-encoding for disposable recipe outputs, preserving the frame timeline."""

import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from tailor.expectations import _rotation_degrees


def _encode(source: Path, dest: Path, crf: int) -> int:
    count = 0
    with av.open(str(source)) as original:
        if len(original.streams) != 1 or len(original.streams.video) != 1:
            raise ValueError(f"{source.name}: expected a single video stream without audio")
        stream = original.streams.video[0]
        rate = stream.average_rate
        if not rate or rate <= 0 or stream.width % 2 or stream.height % 2:
            raise ValueError(f"{source.name}: expected positive frame rate and even dimensions")
        if _rotation_degrees(stream):
            raise ValueError(f"{source.name}: rotated video is unsupported")
        size = stream.width, stream.height
        with av.open(str(dest), "w", format="mp4") as output:
            encoder = output.add_stream("libx264", rate=rate)
            encoder.width, encoder.height = size
            encoder.pix_fmt = "yuv420p"
            encoder.options = {"crf": str(crf)}
            for frame in original.decode(stream):
                if (
                    frame.pts is None
                    or frame.time_base is None
                    or frame.pts * frame.time_base != Fraction(count, 1) / rate
                ):
                    raise ValueError(f"{source.name}: expected a zero-based constant frame rate")
                if (frame.width, frame.height) != size or getattr(frame, "rotation", False):
                    raise ValueError(f"{source.name}: geometry changed or rotated")
                frame.pts = count
                frame.time_base = 1 / rate
                for packet in encoder.encode(frame):
                    output.mux(packet)
                count += 1
            if not count:
                raise ValueError(f"{source.name}: no frames decoded")
            for packet in encoder.encode():
                output.mux(packet)
    assert rate is not None
    with av.open(str(dest)) as verified:
        video = verified.streams.video[0]
        if (video.width, video.height) != size or video.average_rate != rate:
            raise ValueError("encoded dimensions or cadence changed")
        decoded = 0
        for frame in verified.decode(video):
            if (
                frame.pts is None
                or frame.time_base is None
                or frame.pts * frame.time_base != Fraction(decoded, 1) / rate
            ):
                raise ValueError("encoded presentation timestamps changed")
            decoded += 1
        if count != decoded:
            raise ValueError("encoded frame count changed")
    return count


def encode_staged(root: Path, crf: int) -> dict:
    """Replace videos only in the recipe staging tree. Caller discards failures."""
    files = sorted((root / "videos").rglob("*.mp4"))
    if not files:
        raise ValueError("reencode requested but no MP4 videos found")
    count = 0
    with TemporaryDirectory(dir=root.parent) as temp:
        dest = Path(temp) / "output.mp4"
        for path in files:
            try:
                count += _encode(path, dest, crf)
            except av.error.FFmpegError as exc:
                raise ValueError(f"could not encode {path.name}: {exc}") from exc
            dest.replace(path)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    for feature in info.get("features", {}).values():
        if feature.get("dtype") != "video":
            continue
        for key in ("info", "video_info"):
            fields = feature.get(key)
            if isinstance(fields, dict):
                for field, value in (("video.codec", "h264"), ("video.pix_fmt", "yuv420p")):
                    if field in fields:
                        fields[field] = value
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False))
    return {"codec": "h264", "crf": crf, "files": len(files), "frames": count}
