import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_group import (
    reject_brain_override_with_prefix,
    sanitize_brain_prefix,
)
from beam.dataset import brain_id_for as beam_brain_id_for
from locomo.dataset import brain_id_for as locomo_brain_id_for
from longmemeval.dataset import brain_id_for as lme_brain_id_for


def test_default_brain_ids_unchanged():
    assert locomo_brain_id_for("conv-26") == "locomoconv26"
    assert lme_brain_id_for("e47b4ab3aa_abs") == "lmee47b4ab3aaabs"
    assert beam_brain_id_for("100K", "1") == "beam100k1"
    assert beam_brain_id_for("1M", "1") == "beam1m1"


def test_prefix_namespaces_throwaway_brains():
    assert locomo_brain_id_for("conv-26", prefix="locomobeat") == "locomobeatconv26"
    assert lme_brain_id_for("66f24dbb", prefix="lmecurrent") == "lmecurrent66f24dbb"
    assert beam_brain_id_for("1M", "1", prefix="beambeat") == "beambeat1m1"
    assert locomo_brain_id_for("conv-26", prefix="locomobeat") != "locomoconv26"


def test_sanitize_brain_prefix_strips_and_lowercases():
    assert sanitize_brain_prefix(" LocoMo-Beat ") == "locomobeat"
    assert sanitize_brain_prefix(None) is None
    assert sanitize_brain_prefix("  ") is None


def test_sanitize_brain_prefix_rejects_non_alpha_start():
    try:
        sanitize_brain_prefix("1beat")
    except SystemExit as exc:
        assert "letter" in str(exc)
    else:
        raise AssertionError("expected SystemExit")


def test_reject_brain_and_prefix_together():
    try:
        reject_brain_override_with_prefix("locomoconv26", "locomobeat")
    except SystemExit as exc:
        assert "cannot be combined" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
    reject_brain_override_with_prefix("locomoconv26", None)
    reject_brain_override_with_prefix(None, "locomobeat")
