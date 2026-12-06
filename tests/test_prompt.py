from pathlib import Path

import numpy as np

from sitewatch.config import load_config


def test_saved_prompt_matches_configured_classes():
    config = load_config()
    path = Path(config["_root"]) / "config" / "yoloe-11s-prompt.npz"
    with np.load(path, allow_pickle=False) as data:
        names = [str(name) for name in data["names"].tolist()]
        embeddings = data["embeddings"]
        model = str(data["model"].item())
    assert model == "yoloe-11s"
    assert names == [str(name) for name in config["classes"]]
    assert embeddings.dtype == np.float32
    assert embeddings.shape[0] == 1
    assert embeddings.shape[1] == len(names)
    assert np.isfinite(embeddings).all()
