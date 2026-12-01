"""The second held-out configs: apple_test_join_1009.yaml and pear_test_join_1009.yaml are the frozen configs
apple_test_join.yaml and pear_test_join.yaml run on the held-out seeds 1009 to 1011. Every setting is the frozen
config's; only the bundles, the pinned digests, the splits file (the depth splits with 1009 to 1011 under test), the
output folder and the one allowed --rungs list (the judged rungs, no grid) differ. Their requests pass the held-out
checks of the rung configs, and any other rung list or a grid is refused.

Every file is read inside the tests. Nothing here opens a bundle, a cache or an IMU file."""

import hashlib
import re
from pathlib import Path

import pytest
import yaml

from counting.config.eval_schema import EvalAppConfig, SplitsConfig
from counting.config.loader import load_yaml_model
from counting.evaluation.protect import (
    check_test_frozen_request, check_test_lidar_rungs, check_test_lift, check_test_pose_rungs, check_test_rung_protect,
    check_test_rungs, judges_lidar,
)
from counting.evaluation.runner import ProtectionError, check_ladder_request, load_ladder, rung_config

pytestmark = pytest.mark.pose

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "configs" / "eval"
LADDER = "configs/eval/sweeps_pose/ladder_pose.yaml"
SPLITS = "configs/eval/splits_depth_1009.yaml"
BASE_SPLITS = "configs/eval/splits_depth.yaml"
CRITERIA = "configs/eval/criteria_pose.yaml"
OUTPUT = "runs/eval_join_1009"
SEEDS = [1009, 1010, 1011]
# Each config of the second held-out set and the frozen config it repeats.
CONFIGS = {"apple_test_join_1009": ("apple", "apple_test_join"), "pear_test_join_1009": ("pear", "pear_test_join")}
# The one rung list a request may name: the judged rungs.
RUNGS = ["L4_drift", "LVI", "L5VI"]


def _sha256(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _load(name: str) -> EvalAppConfig:
    return load_yaml_model(EVAL / "frozen" / f"{name}.yaml", EvalAppConfig)


def _pins(dump: dict) -> dict:
    """The digests the config dump `dump` pins, taken out of it."""
    return {"det": dump["detector"].pop("digests", None) or {},
            "vo": dump["pose"]["caches"]["vo"].pop("digests", None) or {},
            "vo_dd": dump["pose"]["caches"]["vo_dd"].pop("digests", None) or {},
            "imu_ext": dump["pose"]["imu_files"]["imu_ext"].pop("digests", None) or {}}


def test_splits_list_the_second_held_out_seeds_under_test_only():
    splits = load_yaml_model(ROOT / SPLITS, SplitsConfig)
    base = load_yaml_model(ROOT / BASE_SPLITS, SplitsConfig)
    assert splits.test == SEEDS
    for name in ("dev", "val", "exp", "train"):
        assert getattr(splits, name) == getattr(base, name), name


def test_second_held_out_configs_repeat_the_frozen_configs():
    for name, (crop, base) in CONFIGS.items():
        dump = _load(name).model_dump()
        expected = _load(base).model_dump()
        _pins(expected)
        runs = [f"~/datasets/orchard_synth/{crop}/test_s{seed}_shake" for seed in SEEDS]
        expected.update(run_name=name, runs=runs, output_dir=OUTPUT, protect=dump["protect"])
        pins = _pins(dump)
        assert dump == expected, name
        for pinned in pins.values():
            assert sorted(int(k.split("_")[1][1:]) for k in pinned) in ([], SEEDS), name
            assert all(re.fullmatch(rf"{crop}_s[0-9]+_[0-9a-f]{{8}}", k) for k in pinned), name
            assert all(re.fullmatch(r"[0-9a-f]{64}", v) for v in pinned.values()), name


def test_second_held_out_protect_pins_the_committed_files():
    for name, (_, base) in CONFIGS.items():
        cfg, frozen = _load(name), _load(base)
        section = cfg.protect
        assert (section.ladder.path, section.splits.path, section.criteria.path) == (LADDER, SPLITS, CRITERIA)
        for pinned in (section.ladder, section.splits, section.criteria):
            assert pinned.sha256 == _sha256(pinned.path), (name, pinned.path)
        assert section.ladder == frozen.protect.ladder and section.criteria == frozen.protect.criteria, name
        assert section.judged == frozen.protect.judged == RUNGS, name
        assert section.ladders == [RUNGS] and section.grids == {}, name
        assert section.output_dir == cfg.output_dir == OUTPUT, name


def test_second_held_out_requests_pass_the_held_out_checks():
    ladder = load_ladder(ROOT / LADDER)
    criteria = yaml.safe_load((ROOT / CRITERIA).read_text(encoding="utf-8"))
    files = {"--ladder": Path(LADDER), "--splits": Path(SPLITS), "--criteria": Path(CRITERIA)}
    pins = {"ladder_sha256": _sha256(LADDER), "criteria_sha256": _sha256(CRITERIA), "splits_sha256": _sha256(SPLITS),
            "with_2x2": False, "subsets": False, "criteria": criteria}
    for name in CONFIGS:
        cfg = _load(name)
        check_test_frozen_request(cfg, kind="ladder", files=files, grid_sha256=None, rungs=RUNGS, **pins)
        check_ladder_request(cfg, ladder, RUNGS)
        configs = {n: (n, rung_config(cfg, ladder, n)) for n in RUNGS}
        plain = {n: c for n, (_, c) in configs.items()}
        check_test_rung_protect(cfg, plain)
        check_test_rungs(cfg, plain)
        check_test_pose_rungs(cfg, configs, ladder)
        check_test_lift(cfg, plain)
        check_test_lidar_rungs(cfg, plain, lidar_judged=judges_lidar(criteria))
        with pytest.raises(ProtectionError, match="is not one of the protect.ladders lists"):
            check_test_frozen_request(cfg, kind="ladder", files=files, grid_sha256=None, rungs=["L5VI"], **pins)
        with pytest.raises(ProtectionError, match="is not one of protect.grids"):
            check_test_frozen_request(cfg, kind="sweep", files={**files, "--grid": Path("configs/eval/x.yaml")},
                                      grid_sha256=None, rungs=None, **pins)
