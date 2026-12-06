from sitewatch.media import _ffmpeg_read_command
from sitewatch.youtube import _stream_headers, _stream_url


def test_stream_url_prefers_720p_live_stream():
    info = {
        "formats": [
            {"url": "http://low", "vcodec": "avc1", "height": 144, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://mid", "vcodec": "avc1", "height": 720, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://high", "vcodec": "avc1", "height": 1080, "ext": "mp4", "protocol": "m3u8_native"},
        ]
    }
    assert _stream_url(info) == "http://mid"


def test_stream_headers_follow_the_chosen_format():
    info = {
        "http_headers": {"User-Agent": "top"},
        "formats": [
            {"url": "http://mid", "http_headers": {"User-Agent": "phone", "Referer": "https://www.youtube.com/"}},
        ],
    }
    headers = _stream_headers(info, "http://mid")
    assert headers["User-Agent"] == "phone"
    assert headers["Referer"] == "https://www.youtube.com/"


def test_ffmpeg_command_sends_youtube_headers():
    command = _ffmpeg_read_command(
        "ffmpeg",
        "https://example.test/live.m3u8",
        {"User-Agent": "phone", "Referer": "https://www.youtube.com/"},
        960,
        540,
        8,
    )
    assert command[command.index("-i") + 1] == "https://example.test/live.m3u8"
    assert "phone" in command
    assert "Referer: https://www.youtube.com/" in command[command.index("-headers") + 1]
    assert "-rw_timeout" in command
    assert command[command.index("-live_start_index") + 1] == "-1"


def test_live_prefers_hls_over_a_fragment_url():
    info = {
        "is_live": True,
        "formats": [
            {"url": "http://frag", "vcodec": "avc1", "height": 360, "ext": "mp4", "protocol": "https"},
            {"url": "http://hls", "vcodec": "avc1", "height": 360, "ext": "mp4", "protocol": "m3u8_native"},
        ],
    }
    assert _stream_url(info) == "http://hls"
