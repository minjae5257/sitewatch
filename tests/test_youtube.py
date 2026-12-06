from sitewatch.media import _address_family, _ffmpeg_read_command, _hls_targets
from sitewatch.youtube import _stream_headers, _stream_url, video_id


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


def test_video_id_reads_live_links_and_stream_urls():
    assert video_id("https://www.youtube.com/live/MRQlXXj8Spg?si=abc") == "MRQlXXj8Spg"
    assert video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert video_id("https://manifest.googlevideo.com/id/MRQlXXj8Spg.1/itag/93") == "MRQlXXj8Spg"


def test_address_family_follows_the_signed_ip():
    import socket

    assert _address_family("https://cdn.test/ip/203.0.113.5/file") == socket.AF_INET
    assert _address_family("https://cdn.test/ip/fda3:e722::1/file") == socket.AF_INET6


def test_hls_targets_keep_the_media_segments_and_pick_a_variant():
    segments, variant = _hls_targets("#EXTM3U\n#EXTINF:5.0,\nhttps://cdn.test/a.ts\n", "https://cdn.test/p.m3u8")
    assert segments == ["https://cdn.test/a.ts"]
    assert variant is None
    segments, variant = _hls_targets(
        "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1,RESOLUTION=426x240\nlow.m3u8\n"
        "#EXT-X-STREAM-INF:BANDWIDTH=2,RESOLUTION=640x360\nmid.m3u8\n",
        "https://cdn.test/master.m3u8",
    )
    assert segments == []
    assert variant == "https://cdn.test/mid.m3u8"


def test_live_prefers_hls_over_a_fragment_url():
    info = {
        "is_live": True,
        "formats": [
            {"url": "http://frag", "vcodec": "avc1", "height": 360, "ext": "mp4", "protocol": "https"},
            {"url": "http://hls", "vcodec": "avc1", "height": 360, "ext": "mp4", "protocol": "m3u8_native"},
        ],
    }
    assert _stream_url(info) == "http://hls"
