from sitewatch.youtube import _stream_url


def test_stream_url_prefers_720p_live_stream():
    info = {
        "formats": [
            {"url": "http://low", "vcodec": "avc1", "height": 144, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://mid", "vcodec": "avc1", "height": 720, "ext": "mp4", "protocol": "m3u8_native"},
            {"url": "http://high", "vcodec": "avc1", "height": 1080, "ext": "mp4", "protocol": "m3u8_native"},
        ]
    }
    assert _stream_url(info) == "http://mid"
