import sys
from pathlib import Path
from unittest import mock

import h5py
import onnx
import pytest
import yaml

from salt.main import main
from salt.onnx.to_onnx import main as to_onnx
from salt.utils.get_onnx_metadata import main as get_onnx_metadata
from salt.utils.inputs import write_dummy_file, write_dummy_norm_dict

CONFIG = "GN2/GN2.yaml"
TAU_CONFIGS = {"GN2.yaml"}

GN3_TASKS = [
    "jet_pt_regression",
    "jets_classification",
    "track_vertexing",
    "track_origin",
    "track_type",
]


def run_train(
    tmp_path, config_path, train_args, do_xbb=False, do_mup=False, inc_params=False, is_gn3=False
):
    print(config_path.name)
    incl_taus = config_path.name in TAU_CONFIGS
    tmp_path = Path(tmp_path)
    train_h5_path = tmp_path / "dummy_train_inputs.h5"
    nd_path = tmp_path / "dummy_norm_dict.yaml"
    cd_path = tmp_path / "dummy_class_dict.yaml"
    write_dummy_norm_dict(nd_path, cd_path, is_gn3=is_gn3)
    write_dummy_file(train_h5_path, nd_path, do_xbb, incl_taus, inc_params, is_gn3=is_gn3)

    args = ["fit"]
    args += [f"--config={config_path}"]
    args += [f"--data.norm_dict={nd_path}"]
    args += [f"--data.class_dict={cd_path}"]
    args += [f"--data.train_file={train_h5_path}"]
    args += [f"--data.val_file={train_h5_path}"]
    args += ["--data.num_train=500"]
    args += ["--data.num_val=100"]
    args += ["--data.batch_size=20"]
    args += ["--data.num_workers=0"]
    args += ["--trainer.max_epochs=1"]
    args += ["--trainer.accelerator=cpu"]
    args += ["--trainer.devices=1"]
    args += ["--trainer.num_nodes=1"]
    args += ["--trainer.precision=32-true"]
    args += [f"--trainer.default_root_dir={tmp_path}"]
    args += ["--trainer.logger.init_args.online=False"]

    if train_args:
        args += train_args

    if do_mup:
        from salt.utils.muP_utils.main_muP import main as main_mup

        # skip fit and callbacks
        main_mup(args=args[1:-2])

    main(args)


def run_eval(tmp_path, train_config_path, nd_path, do_xbb=False, is_gn3=False):
    test_h5_path = Path(tmp_path) / "dummy_test_sample_inputs.h5"
    write_dummy_file(test_h5_path, nd_path, do_xbb, is_gn3=is_gn3)

    # Write a modified copy of the config to force writing tracks in the prediction writer,
    # keeping the original training config untouched
    with open(train_config_path) as f:
        config = yaml.safe_load(f)
    for callback in config["trainer"]["callbacks"]:
        if "PredictionWriter" in callback["class_path"]:
            callback["init_args"]["write_tracks"] = True
            break
    eval_config_path = train_config_path.parent / "config_eval.yaml"
    with open(eval_config_path, "w") as f:
        yaml.dump(config, f)
    args = ["test"]

    args += [f"--config={eval_config_path}"]
    args += [f"--data.test_file={test_h5_path}"]
    args += ["--data.num_test=1000"]
    args += ["--data.batch_size=100"]
    main(args)

    # check output h5 files are produced
    h5_dir = train_config_path.parent / "ckpts"
    h5_files = [f for f in h5_dir.iterdir() if f.suffix == ".h5"]
    assert len(h5_files) == 1, f"expected exactly one .h5 in {h5_dir}, found {h5_files}"
    h5_file = h5_files[0]
    with h5py.File(h5_file, "r") as f:
        assert "jets" in f
        assert len(f["jets"]) == 1000
        if "GN2" in str(train_config_path):
            assert "tracks" in f
            assert len(f["tracks"]) == 1000

        if "maskformer" in str(train_config_path):
            assert "truth_hadrons" in f
            assert len(f["truth_hadrons"]) == 1000
            assert f["truth_hadrons"].shape[1] == 5
            required_keys = {
                "MaskFormer_pt",
                "MaskFormer_deta",
                "MaskFormer_dphi",
                "MaskFormer_mass",
                "MaskFormer_Lxy",
                "MaskFormer_pb",
                "MaskFormer_pc",
                "MaskFormer_pnull",
                "class_label",
            }
            print(set(required_keys) - set(f["truth_hadrons"].dtype.names))
            print(set(f["truth_hadrons"].dtype.names) - set(required_keys))
            assert all(k in f["truth_hadrons"].dtype.names for k in required_keys)

            assert "object_masks" in f
            assert f["object_masks"].shape == (1000, 5, 40)
            assert "mask_logits" in f["object_masks"].dtype.names
            assert "truth_mask" in f["object_masks"].dtype.names


def run_onnx(train_dir, args=None):
    ckpt_path = [f for f in (train_dir / "ckpts").iterdir() if f.suffix == ".ckpt"][-1]
    if args is None:
        args = []
    args += [f"--ckpt_path={ckpt_path}"]
    args += ["--track_selection=dipsLoose202102"]

    to_onnx(args)
    get_onnx_metadata([str(train_dir / "network.onnx")])


def run_combined(
    tmp_path,
    config,
    do_eval=True,
    do_onnx=True,
    train_args=None,
    export_args=None,
    do_xbb=False,
    do_mup=False,
    inc_params=False,
    is_gn3=False,
):
    # ignore pytest cli args when running salt cli
    with mock.patch.object(sys, "argv", [sys.argv[0]]):
        # look for the config
        config_path = Path(__file__).parent.parent / "configs" / config
        if not config_path.is_file():
            config_path = Path(__file__).parent / "configs" / config

        # run training
        run_train(tmp_path, config_path, train_args, do_xbb, do_mup, inc_params, is_gn3=is_gn3)

        if do_eval:
            train_dir = [
                x for x in tmp_path.iterdir() if x.is_dir() and (x / "config.yaml").exists()
            ]
            assert len(train_dir) == 1, f"expected exactly one train dir in {tmp_path}"
            train_dir = train_dir[0]
            print(f"Using train_dir {train_dir}.")
            train_config_path = train_dir / "config.yaml"
            nd_path = [x for x in train_dir.iterdir() if x.suffix == ".yaml" and "norm" in str(x)]
            assert len(nd_path) == 1, f"expected exactly one norm dict in {train_dir}"
            nd_path = nd_path[0]
            run_eval(tmp_path, train_config_path, nd_path, do_xbb, is_gn3=is_gn3)
        if do_onnx:
            run_onnx(train_dir, export_args)


def test_GN2(tmp_path) -> None:
    run_combined(tmp_path, CONFIG, do_onnx=False)


def test_GN3V00(tmp_path) -> None:
    run_combined(
        tmp_path, "GN3/GN3PflowMuonsV00.yaml", export_args=["--tasks", *GN3_TASKS], is_gn3=True
    )


def test_GN3V01(tmp_path) -> None:
    run_combined(
        tmp_path,
        "GN3/GN3V01.yaml",
        export_args=["--tasks", "jets_charge", *GN3_TASKS],
        is_gn3=True,
    )


def test_GN2_muP(tmp_path) -> None:
    run_combined(tmp_path, "GN2/GN2_muP.yaml", do_mup=True, do_onnx=False)


def test_GN2emu(tmp_path) -> None:
    run_combined(tmp_path, "GN2/GN2emu.yaml", do_onnx=False)


def test_GN2XE(tmp_path) -> None:
    run_combined(tmp_path, "Xbb/GN2XE.yaml", do_onnx=False, do_xbb=True)


def test_ParT(tmp_path) -> None:
    run_combined(tmp_path, "ParticleTransformer/ParT.yaml", do_onnx=False, is_gn3=True)


def test_DeParT(tmp_path) -> None:
    run_combined(tmp_path, "ParticleTransformer/DeParT.yaml", do_onnx=False, is_gn3=True)


def test_DIPS(tmp_path) -> None:
    run_combined(tmp_path, "legacy/dips.yaml", do_eval=True, do_onnx=True)


def test_DL1(tmp_path) -> None:
    run_combined(tmp_path, "legacy/DL1.yaml", do_eval=True, do_onnx=False)


def test_regression(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression.yaml", do_eval=True, do_onnx=True)


def test_nan_regression(tmp_path) -> None:
    run_combined(tmp_path, "regression/nan_regression.yaml", do_eval=True, do_onnx=False)


def test_regression_gaussian(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression_gaussian.yaml", do_eval=True, do_onnx=True)


def test_regression_betaNLL(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression_betaNLL.yaml", do_eval=True, do_onnx=True)


def test_regression_mdn(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression_mdn.yaml", do_eval=True, do_onnx=True)


def test_regression_multi_target(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression_multi_target.yaml", do_eval=False, do_onnx=False)


def test_regression_weighted(tmp_path) -> None:
    run_combined(tmp_path, "regression/regression_weighted.yaml", do_eval=True, do_onnx=True)


def test_flow(tmp_path) -> None:
    run_combined(tmp_path, "other/flow.yaml", do_eval=False, do_onnx=False)


def test_no_global_inputs(tmp_path) -> None:
    run_combined(tmp_path, "no_global_inputs.yaml", do_eval=False, do_onnx=False)


def test_train_dev(tmp_path) -> None:
    args = ["--trainer.fast_dev_run=2"]
    run_combined(tmp_path, CONFIG, do_eval=False, do_onnx=False, train_args=args)


def test_train_movefilestemp(tmp_path) -> None:
    tmp_path = Path(tmp_path)
    move_path = tmp_path / "dev" / "shm"
    args = [f"--data.move_files_temp={move_path}"]
    run_combined(tmp_path, CONFIG, do_eval=False, do_onnx=False, train_args=args)
    assert not Path(move_path).exists()


def test_truncate_inputs(tmp_path) -> None:
    args = ["--data.num_inputs.tracks=10"]
    run_combined(tmp_path, CONFIG, do_eval=True, do_onnx=False, train_args=args)


def test_truncate_inputs_error(tmp_path) -> None:
    args = ["--data.num_inputs.this_should_error=10"]
    with pytest.raises(ValueError, match="must be a subset of"):
        run_combined(tmp_path, CONFIG, do_eval=False, do_onnx=False, train_args=args)


def test_maskformer(tmp_path) -> None:
    run_combined(tmp_path, "other/MaskFormer.yaml", train_args=None, export_args=["-mf=vertexing"])


def test_param_concat(tmp_path) -> None:
    args = [f"--config={Path(__file__).parent.parent / 'tests' / 'configs' / 'param_concat.yaml'}"]
    run_combined(tmp_path, CONFIG, do_onnx=False, inc_params=True, train_args=args)


def test_param_featurewise(tmp_path) -> None:
    args = [
        f"--config={Path(__file__).parent.parent / 'tests' / 'configs' / 'param_featurewise.yaml'}"
    ]
    run_combined(tmp_path, CONFIG, do_onnx=False, inc_params=True, train_args=args)


def test_gls_weighting(tmp_path) -> None:
    # Ensure that this raises an assertion
    args = ["--model.loss_mode=lol"]
    with pytest.raises(AssertionError):
        run_combined(tmp_path, "legacy/dips.yaml", train_args=args)

    # Should fail, as we still have weights here
    args = ["--model.loss_mode=GLS"]
    with pytest.raises(AssertionError):
        run_combined(tmp_path, "GN2/GN2.yaml", train_args=args)

    # And this *should* work
    run_combined(tmp_path, "legacy/dips.yaml", train_args=args)

    # As above with a floor under the weights, in a fresh dir as the previous inputs are still open
    args = ["--model.loss_mode=GLS", "--model.gls_weight_floor=0.5"]
    floor_path = Path(tmp_path) / "floor"
    floor_path.mkdir()
    run_combined(floor_path, "legacy/dips.yaml", train_args=args)


def test_dwa_weighting(tmp_path) -> None:
    # Should fail, as we still have weights here
    args = ["--model.loss_mode=DWA"]
    with pytest.raises(AssertionError):
        run_combined(tmp_path, "GN2/GN2.yaml", train_args=args)

    # Three epochs, so the weights are actually derived and applied rather than left uniform
    args += ["--trainer.max_epochs=3"]
    run_combined(tmp_path, "legacy/dips.yaml", train_args=args)


def test_hybrid_muon_adamw(tmp_path) -> None:
    # The optimizer class is switched with a config file: jsonargparse cannot override
    # `--model.optimizer_config.class_path` alone on the command line.
    hybrid_path = Path(tmp_path) / "hybrid.yaml"
    hybrid_path.write_text(
        yaml.safe_dump({
            "model": {
                "optimizer_config": {
                    "class_path": "salt.optim.HybridMuonAdamW",
                    "init_args": {"lr": 1.0e-7, "weight_decay": 1.0e-5},
                }
            }
        })
    )
    args = [f"--config={hybrid_path}"]
    run_combined(tmp_path, CONFIG, do_onnx=False, train_args=args)


def test_clamped_inputs(tmp_path) -> None:
    run_combined(tmp_path, "legacy/dips.yaml", train_args=['--model.norm_config={"clamp": 5}'])
    train_dir = next(x for x in tmp_path.iterdir() if x.is_dir() and (x / "config.yaml").exists())
    config = yaml.safe_load((train_dir / "config.yaml").read_text())
    assert config["model"]["norm_config"]["clamp"] == 5
    graph = onnx.load(str(train_dir / "network.onnx")).graph
    assert "Clip" in {node.op_type for node in graph.node}
