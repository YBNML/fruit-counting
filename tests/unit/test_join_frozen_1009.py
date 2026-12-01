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
# The content digests the configs pin, per crop and bundle run id: detection caches (det), pose caches
# (vo, vo_dd) and judged IMU files (imu_ext).
DIGESTS = {
    "apple": {
        "det": {
            "apple_s1009_9bc94586": "2e042f52725ae9ec0f45991e4043e6db91ce1529d7651ff67067f23e1248aed7",
            "apple_s1010_28580da6": "6410aea360dbe8e2c8fa63f75ea4dd732071b5c32c761fb860f455fe6beecb1f",
            "apple_s1011_5e42f6d9": "8b9441d99e2844680dbac7b982a665b10e1790110c65884fa6291774ca4dff50"
        },
        "vo": {
            "apple_s1009_9bc94586": "80a282b66d9ee9ec1cc2d696cd30cebdb1eae9ece0a5ec3fd8d8ee0d83b15b9e",
            "apple_s1010_28580da6": "402e53c22cdddc8b9fcd7295afab68019e1bdc324df0532b9956d98126ee5eea",
            "apple_s1011_5e42f6d9": "3f55314f0ed679e70b0322ebf19752b8eeb29b74b43c3e48ad60f7028fb06f2b"
        },
        "vo_dd": {
            "apple_s1009_9bc94586": "745465e5b885aa9c6fa4ee277f1dc8d3d004e4bfd4b1efc7a548b019808f0776",
            "apple_s1010_28580da6": "71006144936784c40c7cdffbfb6ef5ee1a13f491d6a8f46bef9e89b92673681b",
            "apple_s1011_5e42f6d9": "4f0cb3d2fa45e20159f27dd367c74b860f11ccfa2906b04f1824822f6126f682"
        },
        "imu_ext": {
            "apple_s1009_9bc94586": "75b121ddef44dd069fc880093671853046410e8378bf3ec528ab0d37667acd9a",
            "apple_s1010_28580da6": "c4ecf210e1410021a1c5102c175d28d576ae4cfd9b498a6cd5a15768f0d1f16c",
            "apple_s1011_5e42f6d9": "fe6f96cbabfe6539e483c7e01f071fab9b658366e6e3061e426bde3eec920bfb"
        }
    },
    "pear": {
        "det": {
            "pear_s1009_bdf95402": "b9dc6175fdc4c3e40a2c8804d18b0ab29a583d5ed9e74bd0b16cedf115bc4648",
            "pear_s1010_237c9963": "376d7603b7b6980808e37e2989fcc46bd16892f83e617fb283dc994d308f3cbc",
            "pear_s1011_1747afa2": "9c4241610904833836434981118937aeeebc870644f310540115b6fc23a7a165"
        },
        "vo": {
            "pear_s1009_bdf95402": "87dc05d5a0c30a5f692a425dbeda51b172d8a3a3ac1e529f19c618e4bf657d18",
            "pear_s1010_237c9963": "cf2752925e6d4180e2046697ed83779439e7726b878f8aeb6fdd9e5fe7cef54f",
            "pear_s1011_1747afa2": "10dda93e86f1d0e4a3ff182b3c687d67420a85158f1c4abe6a84be12493b118f"
        },
        "vo_dd": {
            "pear_s1009_bdf95402": "a19ae7b6f7a385b34ff43c634d12aa4300c55d5f4d58742cd024a5c359f7ee4a",
            "pear_s1010_237c9963": "42862394d032b830ad5de8508c77a6e51cae1ba89fffd3cd3e16295384eac28e",
            "pear_s1011_1747afa2": "3d67fa22017f9742c226029d6a1cf457fbd17bef250e7ca35065e1784945698c"
        },
        "imu_ext": {
            "pear_s1009_bdf95402": "140f5964d8ae41db83f6daa234d831f90a337a04b9e9f35177965a9fcf14ec5e",
            "pear_s1010_237c9963": "de33c02b05e92bb1a0222697131e35b1a644245f6426b5ac6815093edc847cfd",
            "pear_s1011_1747afa2": "86846641efb760aca74d250bbf5a4ee6605ef581c146003d39148b7484f7cfcc"
        }
    }
}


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
        assert pins == DIGESTS[crop], name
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
