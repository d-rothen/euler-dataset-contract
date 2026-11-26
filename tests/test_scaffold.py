"""``euler-suite init``: the rendered project, and the project working end to end.

The unit tests need nothing but this package. ``test_project_end_to_end``
(marked ``real``) creates a small ds-crawler dataset, scaffolds a project, edits
only the dataset paths in experiment.toml and runs train.py, infer.py and
evaluate.py; it is skipped unless torch and the suite packages are installed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from euler_dataset_contract import scaffold
from euler_dataset_contract.scaffold import ScaffoldError, init_project, render_project
from euler_dataset_contract.suite_cli import main

TASKS = ("depth", "rgb", "generic")
PLACEHOLDER_ROOT = "/path/to/dataset"

#: What each euler-eval task scores (euler-eval's evaluator_capability_report).
EVAL_TASK_KEYS = {
    "depth.dense": {"gt": "depth", "prediction": "depth"},
    "rgb.restoration": {"gt": "rgb", "prediction": "rgb"},
}

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None


def _files(task: str, name: str = "my-model") -> dict[str, scaffold.ScaffoldFile]:
    return {item.path: item for item in render_project(name, task)}


def _toml(text: str) -> dict:
    if tomllib is None:
        pytest.skip("tomllib needs Python 3.11")
    return tomllib.loads(text)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_manifest_lists_the_tasks_and_their_templates_exist():
    manifest = scaffold.scaffold_manifest()
    assert manifest["contract"] == {"kind": "euler_scaffold_manifest", "version": "1.0"}
    assert tuple(scaffold.tasks()) == TASKS
    paths = scaffold.template_paths()
    assert "common/train.py.tmpl" in paths
    assert {f"{task}/model.py.tmpl" for task in TASKS} <= set(paths)
    for path in paths:  # every template the manifest names ships with the package
        assert scaffold._template(path)


@pytest.mark.parametrize("task", TASKS)
def test_every_file_renders_without_unrendered_markers(task):
    files = _files(task, "my-depth-model")
    assert set(files) == set(scaffold.scaffold_manifest()["files"])
    for path, item in files.items():
        assert "@@" not in item.content, path
        assert item.content.endswith("\n"), path
    assert 'name = "my-depth-model"' in files["experiment.toml"].content
    assert 'name = "my-depth-model"' in files["pyproject.toml"].content
    assert "# my-depth-model" in files["README.md"].content


@pytest.mark.parametrize("task", TASKS)
def test_python_files_compile_and_config_files_parse(task):
    files = _files(task)
    for path, item in files.items():
        if path.endswith(".py"):
            compile(item.content, path, "exec")
        elif path.endswith(".json") and path != "launch/infer/pipeline.json":
            json.loads(item.content)
    pyproject = _toml(files["pyproject.toml"].content)
    requirements = " ".join(pyproject["project"]["dependencies"])
    for floor in (
        "euler-dataset-contract>=0.24",
        "euler-train[images]>=2.17",
        "euler-loading[gpu]>=2.49",
        "euler-inference>=2.17",
        "euler-eval>=3.5",
        "torch",
    ):
        assert floor in requirements
    experiment = _toml(files["experiment.toml"].content)
    assert set(experiment) >= {"experiment", "data", "model", "train", "eval"}


def test_pipeline_file_holds_euler_view_output_tokens():
    content = _files("depth")["launch/infer/pipeline.json"].content
    for token in (
        "{{__pipeline_output_root}}",
        "{{__pipeline_outputs_manifest_path}}",
        "{{__pipeline_output_targets_json}}",
    ):
        assert token in content
    filled = content.replace("{{__pipeline_output_targets_json}}", "[]")
    assert json.loads(filled)["output_targets"] == []


def _modalities(experiment: dict) -> dict[str, dict]:
    return {name: entry for name, entry in experiment["data"].items() if isinstance(entry, dict)}


@pytest.mark.parametrize(
    ("task", "inputs", "targets", "eval_task"),
    [
        ("depth", {"rgb": "rgb"}, {"depth": "depth"}, "depth.dense"),
        ("rgb", {"hazy": "rgb"}, {"clear": "rgb"}, "rgb.restoration"),
        ("generic", {"rgb": "rgb"}, {"target": "depth"}, "depth.dense"),
    ],
)
def test_task_variants_agree_across_their_files(task, inputs, targets, eval_task):
    files = _files(task)
    experiment = _toml(files["experiment.toml"].content)
    modalities = _modalities(experiment)
    roles = {"input": inputs, "target": targets}
    for role, expected in roles.items():
        found = {
            name: entry.get("key", name)
            for name, entry in modalities.items()
            if entry["role"] == role
        }
        assert found == expected
    for name, entry in modalities.items():
        assert {"train", "val", "test"} <= set(entry), name
        assert entry["train"].startswith(PLACEHOLDER_ROOT)
    assert experiment["eval"]["task"] == eval_task
    assert scaffold.tasks()[task]["eval_task"] == eval_task

    # eval.json configures what the task scores, from modalities that exist.
    config = json.loads(files["eval.json"].content)
    keys = EVAL_TASK_KEYS[eval_task]
    assert keys["gt"] in config["gt"]
    assert keys["prediction"] in config["datasets"][0]
    references = re.findall(r"\$\{([^}]+)\}", files["eval.json"].content)
    for reference in references:
        parts = reference.split(".")
        if parts[0] == "data":
            assert parts[1] in modalities and parts[2] in {"train", "val", "test"}
        elif parts[0] == "prediction":
            assert parts[1] in targets
        else:
            assert reference == "experiment.name"

    # The launch scripts override modalities experiment.toml has.
    for kind in ("train", "infer", "evaluate"):
        script = files[f"launch/{kind}/run.sh"].content
        named = set(re.findall(r"--set data\.([A-Za-z0-9_-]+)\.", script))
        named |= set(re.findall(r"--prediction ([A-Za-z0-9_-]+)=", script))
        assert named and named <= set(modalities), (kind, named)

    # model.py predicts the targets by name.
    model = files["model.py"].content
    assert "class Model(nn.Module)" in model
    assert "def forward(self, batch" in model and "def loss(self, predictions" in model
    assert "TODO" in model


def test_model_py_is_the_only_file_that_differs_by_more_than_names():
    common = [
        path
        for path, entry in scaffold.scaffold_manifest()["files"].items()
        if entry["template"].startswith("common/")
    ]
    depth, rgb = _files("depth", "same"), _files("rgb", "same")
    for path in common:
        if path in {"README.md", "pyproject.toml"}:
            continue  # name the task
        assert depth[path].content == rgb[path].content, path
    assert depth["model.py"].content != rgb["model.py"].content


_PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")


@pytest.mark.parametrize("task", TASKS)
def test_launch_scripts_use_typed_euler_view_placeholders(task):
    files = _files(task)
    for kind in ("train", "infer", "evaluate"):
        script = files[f"launch/{kind}/run.sh"]
        assert script.executable
        assert script.content.startswith("#!/bin/bash\n")
        assert "{{__env_activate}}" in script.content
        assert "euler-suite doctor" in script.content
        tokens = _PLACEHOLDER.findall(script.content)
        assert tokens
        for token in tokens:
            # euler-view's new templates type every input; only system tokens are bare.
            assert token.startswith("__") or ":" in token, token
        settings = json.loads(files[f"launch/{kind}/euler-view.json"].content)
        assert settings["run_type"] in {"training", "inference", "evaluation"}
        assert settings["shell_script"] == "run.sh"
        for name in settings["config_files"]:
            assert f"launch/{kind}/{name}" in files
        scalars = {
            token.split(":", 1)[1]
            for token in tokens
            if token.split(":", 1)[0] in {"str", "int", "float", "bool", "path", "json"}
        }
        assert scalars <= set(settings["default_parameters"]), scalars
    assert "{{checkpoint.path:selected_checkpoint}}" in files["launch/infer/run.sh"].content
    assert "{{__config_path:pipeline.json}}" in files["launch/infer/run.sh"].content
    assert "role=pred,source=generated_output" in files["launch/evaluate/run.sh"].content


def test_unknown_task_and_bad_names_are_refused():
    with pytest.raises(ScaffoldError, match="unknown task 'segmentation'"):
        render_project("demo", "segmentation")
    for name in ("1model", "my model", "", "../up"):
        with pytest.raises(ScaffoldError, match="cannot name a project"):
            render_project(name, "depth")


# ---------------------------------------------------------------------------
# Writing a project
# ---------------------------------------------------------------------------


def test_init_writes_the_project(tmp_path):
    target = tmp_path / "demo"
    written = init_project(target, task="rgb")
    relative = sorted(path.relative_to(target).as_posix() for path in written)
    assert relative == sorted(scaffold.scaffold_manifest()["files"])
    assert (target / ".gitignore").is_file()
    run_sh = target / "launch" / "train" / "run.sh"
    assert run_sh.stat().st_mode & stat.S_IXUSR
    assert 'name = "demo"' in (target / "experiment.toml").read_text()


def test_init_into_an_empty_existing_directory(tmp_path):
    target = tmp_path / "empty"
    target.mkdir()
    init_project(target)
    assert (target / "model.py").is_file()


def test_init_refuses_a_non_empty_directory_unless_forced(tmp_path):
    target = tmp_path / "busy"
    target.mkdir()
    (target / "notes.txt").write_text("keep me\n")
    (target / "model.py").write_text("# my old model\n")
    with pytest.raises(ScaffoldError, match=r"is not empty \(model.py, notes.txt\).*--force"):
        init_project(target)
    assert (target / "model.py").read_text() == "# my old model\n"

    init_project(target, force=True)
    assert (target / "notes.txt").read_text() == "keep me\n"
    assert "class Model(nn.Module)" in (target / "model.py").read_text()


def test_init_refuses_a_file_target(tmp_path):
    target = tmp_path / "file"
    target.write_text("x")
    with pytest.raises(ScaffoldError, match="not a directory"):
        init_project(target, force=True)


def test_cli_init_prints_the_tree_and_next_steps(tmp_path, capsys):
    target = tmp_path / "my-depth-model"
    assert main(["init", str(target), "--task", "depth"]) == 0
    out = capsys.readouterr().out
    assert "Created" in out and "(depth task, 19 files)" in out
    assert "my-depth-model/" in out
    assert "├── model.py" in out and "│   ├── train/" in out
    assert "euler-suite doctor" in out and "python train.py" in out
    assert (target / "launch" / "evaluate" / "run.sh").is_file()


def test_cli_init_refuses_a_non_empty_directory_with_a_hint(tmp_path, capsys):
    target = tmp_path / "busy"
    target.mkdir()
    (target / "data.csv").write_text("1\n")
    assert main(["init", str(target)]) == 2
    err = capsys.readouterr().err
    assert "is not empty" in err and "--force" in err
    assert not (target / "model.py").exists()
    assert main(["init", str(target), "--force", "--task", "generic"]) == 0
    assert (target / "model.py").is_file() and (target / "data.csv").is_file()


def test_cli_init_rejects_an_unknown_task(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["init", str(tmp_path / "x"), "--task", "segmentation"])
    assert exc.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_python_m_entry_point_has_init(tmp_path):
    from euler_dataset_contract.__main__ import main as module_main

    assert module_main(["init", str(tmp_path / "via-module"), "--task", "rgb"]) == 0
    assert (tmp_path / "via-module" / "eval.json").is_file()


def test_render_tree_lists_directories_first():
    tree = scaffold.render_tree(["b.py", "a/x.sh", "a/c/y.json", ".g"])
    assert tree.splitlines() == [
        "├── a/",
        "│   ├── c/",
        "│   │   └── y.json",
        "│   └── x.sh",
        "├── .g",
        "└── b.py",
    ]


# ---------------------------------------------------------------------------
# End to end: dataset -> init -> train -> infer -> evaluate
# ---------------------------------------------------------------------------

_E2E_MODULES = ("torch", "PIL", "ds_crawler", "euler_loading", "euler_train", "euler_inference", "euler_eval")


def _missing_modules() -> list[str]:
    return [name for name in _E2E_MODULES if importlib.util.find_spec(name) is None]


def _index_scopes(root: Path, family: str, scopes: dict[str, dict]) -> Path:
    """Index one ds-crawler scope per modality and write aligned train/val splits.

    The layout follows euler-known-datasets: one root, one scope per modality
    (``.ds_crawler/<scope>/``) with a dataset head naming its euler-loading
    loader, indexed with ds-crawler regexes, and the same ``train``/``val``
    split (6 and 2 samples) in every scope.
    """
    from ds_crawler import (
        build_crawler_config,
        build_dataset_head,
        collect_qualified_ids,
        create_mapped_dataset_splits,
        index_dataset_from_files,
        save_dataset_index,
    )

    qualified = []
    for scope, spec in scopes.items():
        head = build_dataset_head(
            dataset={"id": family, "name": family, "attributes": {"gt": True}},
            modality=spec["modality"],
            # Virtual KITTI 2's format: 8-bit rgb, 16-bit depth in centimetres.
            addons={
                "euler_loading": {"version": "1.0", "loader": "vkitti2", "function": spec["function"]}
            },
        )
        indexing = {
            "id": {"regex": rf"^{scope}/[^/]+/(?P<frame>\d+)\.png$", "join_char": "+"},
            "hierarchy": {"regex": rf"^{scope}/(?P<scene>[^/]+)/", "separator": ":"},
            "files": {"extensions": [".png"]},
        }
        config = build_crawler_config(head=head, indexing=indexing, metadata_scope=scope)
        config["head"] = head
        output = index_dataset_from_files(
            config, [root / path for path in spec["files"]], base_path=root, strict=True
        )
        save_dataset_index(root, output, metadata_scope=scope)
        qualified = sorted(collect_qualified_ids(output))
    splits = {"train": [list(q) for q in qualified[:6]], "val": [list(q) for q in qualified[6:]]}
    for scope in scopes:
        create_mapped_dataset_splits(root, {"splits": splits}, metadata_scope=scope)
    return root


def _synthetic_frames(scenes: int = 2, frames: int = 4):
    """(relative stem, rgb in [0, 1], depth in metres) of a small synthetic scene set."""
    import numpy as np

    rng = np.random.default_rng(0)
    height, width = 24, 32
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    for scene in range(scenes):
        for frame in range(frames):
            depth = (2.0 + 18.0 * (1.0 - rows)) * np.ones((1, width), np.float32)
            top, left = rng.integers(0, height // 2), rng.integers(0, width // 2)
            depth[top : top + height // 3, left : left + width // 3] = rng.uniform(1.5, 6.0)
            shade = 1.0 - depth / 25.0
            rgb = np.stack([shade, 0.5 * shade + 0.2, np.full_like(shade, 0.3)], axis=-1)
            rgb = np.clip(rgb + rng.normal(0.0, 0.02, rgb.shape), 0.0, 1.0)
            yield f"scene_{scene:02d}/{frame:04d}.png", rgb, depth


def _save(root: Path, relative: str, array) -> str:
    from PIL import Image

    (root / relative).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(root / relative)
    return relative


def make_depth_dataset(root: Path) -> Path:
    """8 rgb PNGs and 16-bit depth PNGs (centimetres), scopes ``rgb`` and ``depth``."""
    import numpy as np

    rgb_files, depth_files = [], []
    for stem, rgb, depth in _synthetic_frames():
        rgb_files.append(_save(root, f"rgb/{stem}", np.round(rgb * 255).astype(np.uint8)))
        depth_files.append(_save(root, f"depth/{stem}", np.round(depth * 100).astype(np.uint16)))
    return _index_scopes(
        root,
        "synthdepth",
        {
            "rgb": {"modality": {"key": "rgb", "meta": {"range": [0, 255]}}, "function": "rgb", "files": rgb_files},
            "depth": {
                "modality": {
                    "key": "depth",
                    "meta": {"radial_depth": False, "scale_to_meters": 0.01, "range": [0, 65535]},
                },
                "function": "depth",
                "files": depth_files,
            },
        },
    )


def make_restoration_dataset(root: Path) -> Path:
    """8 clear rgb PNGs and their hazy versions, scopes ``hazy`` and ``clear``."""
    import numpy as np

    files: dict[str, list[str]] = {"hazy": [], "clear": []}
    for stem, rgb, depth in _synthetic_frames():
        transmission = np.exp(-0.08 * depth)[..., None]
        hazy = rgb * transmission + 0.8 * (1.0 - transmission)
        files["clear"].append(_save(root, f"clear/{stem}", np.round(rgb * 255).astype(np.uint8)))
        files["hazy"].append(_save(root, f"hazy/{stem}", np.round(hazy * 255).astype(np.uint8)))
    rgb_modality = {"key": "rgb", "meta": {"range": [0, 255]}}
    return _index_scopes(
        root,
        "synthfog",
        {scope: {"modality": rgb_modality, "function": "rgb", "files": paths} for scope, paths in files.items()},
    )


def _digests(project: Path) -> dict[str, str]:
    return {
        path.relative_to(project).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in project.rglob("*")
        if path.is_file()
        and "outputs" not in path.relative_to(project).parts
        and "__pycache__" not in path.parts
    }


def _run(project: Path, *args: str, env: dict[str, str]) -> str:
    result = subprocess.run(
        [sys.executable, *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, f"{args} failed:\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    return result.stdout


#: Per task: the dataset builder, the target (prediction slot), its dataset type
#: and the euler-eval task.
E2E_TASKS = {
    "depth": (make_depth_dataset, "depth", "depth", "depth.dense"),
    "rgb": (make_restoration_dataset, "clear", "rgb", "rgb.restoration"),
}


@pytest.mark.real
@pytest.mark.skipif(bool(_missing_modules()), reason=f"needs {', '.join(_missing_modules())}")
@pytest.mark.parametrize("task", sorted(E2E_TASKS))
def test_project_end_to_end(tmp_path, task):
    """A dataset, ``euler-suite init``, the dataset paths, and the three scripts."""
    build, target, dataset_type, eval_task = E2E_TASKS[task]
    dataset = build(tmp_path / "data" / "synthetic")
    project = tmp_path / "demo"
    assert main(["init", str(project), "--task", task]) == 0

    # The only edit: the dataset paths in experiment.toml.
    experiment = project / "experiment.toml"
    rendered = experiment.read_text()
    assert rendered.count(PLACEHOLDER_ROOT) == 6
    experiment.write_text(rendered.replace(PLACEHOLDER_ROOT, str(dataset)))
    before = _digests(project)

    # As inside an euler-view launch: the files record the launch and experiment.
    env = {
        **os.environ,
        "EULER_LAUNCH_ID": "launch-e2e",
        "EULER_EXPERIMENT_ID": "experiment-e2e",
        "CUDA_VISIBLE_DEVICES": "",
    }

    # 1. train.py: an euler-train run with metrics and checkpoints.
    out = _run(project, "train.py", "--set", "train.epochs=2", env=env)
    assert "epoch 2/2" in out
    (run_dir,) = (project / "outputs" / "runs").iterdir()
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["contract"] == {"kind": "euler_train_run", "version": "1.0"}
    assert meta["status"] == "completed"
    assert meta["launch"]["id"] == "launch-e2e"
    assert meta["experiment"]["id"] == "experiment-e2e"
    assert set(meta["datasets"]) == {"train", "val"}
    train_records = [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines()]
    val_records = [json.loads(line) for line in (run_dir / "val.jsonl").read_text().splitlines()]
    assert train_records and all("loss" in record for record in train_records)
    assert [record["epoch"] for record in val_records] == [0, 1]
    assert all("loss" in record for record in val_records)
    # Validation: euler-eval's validation set of the [eval] task, one pass per epoch.
    validation_dir = run_dir / "validation" / "val"
    declared = json.loads((validation_dir / "set.json").read_text())
    assert declared["kind"] == "euler.validation_set"
    assert declared["protocol"]["task"] == eval_task
    passes = [json.loads(line) for line in (validation_dir / "passes.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in passes] == [0, 1]
    assert meta["validation_sets"]["val"]
    checkpoints = meta["checkpoints"]
    assert [Path(c["path"]).name for c in checkpoints] == ["epoch_0.pt", "epoch_1.pt"]
    assert all(Path(c["path"]).is_file() for c in checkpoints)
    best = [c for c in checkpoints if c.get("is_best")]
    assert len(best) == 1 and best[0]["selection_metric"] == "loss"
    assert list((run_dir / "outputs").glob(f"epoch_1_step_*/{target}/pred/*.png"))

    # 2. infer.py: a predictions dataset with pipeline_outputs.json 1.1.
    _run(project, "infer.py", env=env)
    (predictions,) = (project / "outputs" / "predictions").iterdir()
    manifest = json.loads((predictions / ".euler_pipeline" / "pipeline_outputs.json").read_text())
    assert manifest["contract"] == {"kind": "pipeline_outputs", "version": "1.1"}
    assert manifest["lineage"]["launchId"] == "launch-e2e"
    assert manifest["lineage"]["experimentId"] == "experiment-e2e"
    assert manifest["lineage"]["model"]["checkpoint"]["path"] == best[0]["path"]
    (output,) = manifest["outputs"]
    assert (output["slot"], output["datasetType"]) == (target, dataset_type)
    assert output["metadata"]["fileCount"] == 2
    head = json.loads((predictions / target / ".ds_crawler" / "dataset-head.json").read_text())
    assert head["modality"]["key"] == dataset_type
    assert head["addons"]["euler_loading"]["loader"] == "generic_dense_depth"
    # The contract's default storage format of the key, not a table of the project.
    from euler_dataset_contract import storage_format

    stored = storage_format(dataset_type)
    files = sorted((predictions / target).rglob(f"*.{stored['file_type']}"))
    assert len(files) == 2
    if task == "depth":
        meta = head["modality"]["meta"]
        assert meta["scale_to_meters"] == stored["scale"] == 1.0
        # The range written, not a placeholder: within the model's (0, max_depth).
        assert 0.0 < meta["range"][0] <= meta["range"][1] < 80.0
    else:
        assert head["modality"]["meta"]["range"] == stored["range"] == [0, 255]

    # 3. evaluate.py: euler-eval results in the predictions' .eval/.
    _run(project, "evaluate.py", env=env)
    results = json.loads((predictions / target / ".eval" / "eval.json").read_text())
    evaluation_dir = project / "outputs" / "evaluations" / predictions.name
    assert (evaluation_dir / "config.json").is_file()
    assert (evaluation_dir / "sanity_check_report.json").is_file()
    assert results["meta"]["task"] == eval_task
    # The validation pass of the epoch whose checkpoint infer.py used scored the
    # same images with the same euler-eval code as the offline evaluation.
    best_epoch = int(Path(best[0]["path"]).stem.split("_")[-1])
    validated = next(record for record in passes if record["epoch"] == best_epoch)["metrics"]
    if task == "depth":
        offline = results["depth"]["eval"]["metric"]["standard"]["image_mean"]
        names = [name for name in validated if ".standard.image_mean." in name]
        assert {"absrel", "rmse", "delta1", "mae"} <= {name.rsplit(".", 1)[-1] for name in names}
        for name in names:
            assert validated[name] == pytest.approx(
                offline[name.rsplit(".", 1)[-1]], rel=1e-4, abs=1e-6
            ), name
    else:
        offline = results["rgb"]["eval"]["image_quality"]
        assert {"psnr", "ssim"} <= set(offline)
        # The offline evaluation reads 8-bit PNG predictions, validation the
        # model's float output: the same code, values within that quantization.
        assert validated["rgb.eval.image_quality.psnr"] == pytest.approx(offline["psnr"], rel=5e-3)
        assert validated["rgb.eval.image_quality.ssim"] == pytest.approx(offline["ssim"], rel=5e-3)

    # Nothing but experiment.toml was edited, and the scripts wrote only below outputs/.
    assert _digests(project) == before
