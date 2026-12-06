from __future__ import annotations

import re


def prepare_source(value):
    from sitewatch.media import parse_source

    parsed = parse_source(value)
    if isinstance(parsed, str) and is_youtube(parsed):
        info = resolve_youtube(parsed)
        return info["stream_url"], info
    return parsed, None


def is_youtube(value: str) -> bool:
    text = str(value).strip().lower()
    return "youtube.com/" in text or "youtu.be/" in text


_VIDEO_ID = re.compile(r"(?:youtu\.be/|/live/|/embed/|/shorts/|[?&]v=|/id/)([A-Za-z0-9_-]{6,})")


def video_id(value: str) -> str | None:
    match = _VIDEO_ID.search(str(value))
    return match.group(1) if match else None


class _QuietLogger:
    def debug(self, msg):
        return None

    def info(self, msg):
        return None

    def warning(self, msg):
        return None

    def error(self, msg):
        return None


def resolve_youtube(url: str) -> dict:
    """공개 유튜브 주소에서 OpenCV가 읽을 재생 주소를 고른다."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp가 없습니다. pip install yt-dlp 후 다시 실행해 주세요.") from exc

    # 웹 클라이언트는 "The page needs to be reloaded"로 거절된다.
    # 안드로이드 클라이언트는 실시간 방송의 HLS 주소를 주고, OpenCV가 그 주소를 읽는다.
    attempts = (
        {"youtube": {"player_client": ["android"]}},
        {"youtube": {"player_client": ["ios"]}},
        None,
    )
    last_error = None
    info = None
    for extractor_args in attempts:
        options = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 12,
            "retries": 0,
            "extractor_retries": 0,
            "fragment_retries": 0,
            "logger": _QuietLogger(),
            # 실시간 방송은 영상·음성이 분리된 주소만 있다. 합본(best)을 요구하면 형식이 없다고 실패한다.
            "format": "bv*[height<=480]/bv*/b",
        }
        if extractor_args:
            options["extractor_args"] = extractor_args
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(str(url).strip(), download=False)
        except Exception as exc:
            last_error = exc
            info = None
            continue
        if info is not None:
            break
    if info is None:
        raise RuntimeError(f"유튜브 주소를 열지 못했습니다: {last_error}") from last_error
    if "entries" in info:
        entries = [item for item in info["entries"] or [] if item]
        if not entries:
            raise RuntimeError("재생할 유튜브 영상을 찾지 못했습니다.")
        info = entries[0]
    stream = _stream_url(info)
    return {
        "stream_url": stream,
        "title": str(info.get("title") or "유튜브 영상"),
        "is_live": bool(info.get("is_live")),
        "webpage_url": str(info.get("webpage_url") or url),
        "http_headers": _stream_headers(info, stream),
    }


def _stream_headers(info: dict, url: str) -> dict:
    """OpenCV는 이 헤더를 못 보내서 유튜브가 거절한다. ffmpeg에 넘긴다."""
    headers = {str(key): str(value) for key, value in (info.get("http_headers") or {}).items()}
    for fmt in info.get("formats") or []:
        if fmt.get("url") != url:
            continue
        for key, value in (fmt.get("http_headers") or {}).items():
            headers[str(key)] = str(value)
        break
    return headers


def _stream_url(info: dict) -> str:
    formats = []
    for fmt in info.get("formats") or []:
        url = fmt.get("url")
        if not url or fmt.get("vcodec") in (None, "none"):
            continue
        height = int(fmt.get("height") or 10000)
        ext = str(fmt.get("ext") or "")
        protocol = str(fmt.get("protocol") or "")
        # 실시간의 https 조각 주소는 파일이 아니라서 ffmpeg가 첫 화면을 기다리다 멈추다.
        live = bool(info.get("is_live"))
        score = 0
        if height <= 720:
            score += 30
        if 360 <= height <= 720:
            score += 20
        if ext == "mp4":
            score += 10
        if "m3u8" in protocol:
            score += 50 if live else 8
        elif protocol.startswith("http"):
            score += -30 if live else 25
        formats.append((score, -min(height, 720), url))
    if formats:
        formats.sort(reverse=True)
        return formats[0][2]
    direct = info.get("url")
    if direct and "youtube.com/watch" not in str(direct):
        return str(direct)
    raise RuntimeError("재생 주소를 찾지 못했습니다. 공개된 유튜브 주소인지 확인해 주세요.")
