"""Testler gerçek experiments/ dosyalarını kirletmesin diye yolları geçici klasöre yönlendirir."""

import pytest

from kripto_lab import config


@pytest.fixture(autouse=True)
def _isolate_experiment_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRIALS_PATH", tmp_path / "trials.csv")
    monkeypatch.setattr(config, "DEMO_TRIALS_PATH", tmp_path / "demo_trials.csv")
    monkeypatch.setattr(config, "HOLDOUT_AUDIT_PATH", tmp_path / "holdout_unlocks.csv")
