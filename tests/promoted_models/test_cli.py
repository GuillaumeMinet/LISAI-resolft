from __future__ import annotations

import io
from pathlib import Path

from lisai.runs.cli import build_parser as build_runs_parser


class InteractiveInput(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_runs_promote_cli_supports_checkpoint_and_overwrite():
    parser = build_runs_parser()
    args = parser.parse_args(
        ["promote", "run_a", "--name", "hdn-vimentin", "--checkpoint", "last", "--overwrite"]
    )

    assert args.checkpoint == "last"
    assert args.overwrite is True



def test_runs_promote_cli_supports_inference_config():
    parser = build_runs_parser()
    args = parser.parse_args(
        ["promote", "run_a", "--name", "hdn-vimentin", "--inference-config", "hdn_sup"]
    )

    assert args.inference_config == "hdn_sup"

def test_models_remove_cli_requires_confirmation(monkeypatch, capsys):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli
    from lisai.promoted_models.schema import PromotedModelRegistry, PromotedModelRegistryEntry

    registry = PromotedModelRegistry(
        models={
            "demo-model": PromotedModelRegistryEntry(
                source_run_id="01ARZ3NDEKTSV4RRFFQ69G5FAV",
                path="demo-model",
                created_at=datetime(2026, 8, 27, tzinfo=timezone.utc),
            )
        }
    )
    monkeypatch.setattr(models_cli, "load_promoted_model_registry", lambda **kwargs: registry)
    called = []
    monkeypatch.setattr(models_cli, "remove_promoted_model", lambda name, **kwargs: called.append(name))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")

    result = models_cli.main(["remove", "demo-model"])

    assert result == 0
    assert called == []
    assert "Removal cancelled." in capsys.readouterr().out


def test_models_remove_cli_yes_skips_confirmation(monkeypatch, capsys):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli
    from lisai.promoted_models.schema import PromotedModelRegistry, PromotedModelRegistryEntry

    registry = PromotedModelRegistry(
        models={
            "demo-model": PromotedModelRegistryEntry(
                source_run_id="01ARZ3NDEKTSV4RRFFQ69G5FAV",
                path="demo-model",
                created_at=datetime(2026, 8, 27, tzinfo=timezone.utc),
            )
        }
    )
    monkeypatch.setattr(models_cli, "load_promoted_model_registry", lambda **kwargs: registry)
    monkeypatch.setattr(
        "builtins.input",
        lambda prompt: (_ for _ in ()).throw(AssertionError("input should not be called")),
    )
    removed = SimpleNamespace(name="demo-model", model_dir="/tmp/demo-model")
    monkeypatch.setattr(models_cli, "remove_promoted_model", lambda name, **kwargs: removed)

    result = models_cli.main(["remove", "demo-model", "--yes"])

    assert result == 0
    assert "Removed model: demo-model" in capsys.readouterr().out


def test_models_download_cli_install_composes_existing_installer(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli

    archive = tmp_path / "demo-model.lisai.zip"
    monkeypatch.setattr(
        models_cli,
        "download_model",
        lambda name, overwrite=False, **kwargs: SimpleNamespace(
            name=name,
            archive_path=archive,
            archive_sha256="a" * 64,
            status="reused",
        ),
    )
    called = []
    monkeypatch.setattr(
        models_cli,
        "install_model_archive",
        lambda path, **kwargs: called.append(path)
        or SimpleNamespace(
            model=SimpleNamespace(
                manifest=SimpleNamespace(name="demo-model"),
                model_dir=tmp_path / "models" / "demo-model",
            )
        ),
    )

    result = models_cli.main(["download", "demo-model", "--install"])

    assert result == 0
    assert called == [archive]
    output = capsys.readouterr().out
    assert "Existing archive checksum verified; reusing it." in output
    assert "Installed model: demo-model" in output


def test_models_download_cli_prompts_before_replacing_checksum_conflict(
    monkeypatch, capsys, tmp_path
):
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli
    from lisai.promoted_models.download import DownloadConflictError

    archive = tmp_path / "demo-model.lisai.zip"
    calls = []

    def fake_download(name, overwrite=False, paths=None):
        calls.append(overwrite)
        if not overwrite:
            raise DownloadConflictError(
                path=archive,
                expected_sha256="a" * 64,
                actual_sha256="b" * 64,
            )
        return SimpleNamespace(
            name=name,
            archive_path=archive,
            archive_sha256="a" * 64,
            status="overwritten",
        )

    monkeypatch.setattr(models_cli, "download_model", fake_download)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")

    result = models_cli.main(["download", "demo-model"])

    assert result == 0
    assert calls == [False, True]
    assert "Replaced the existing archive after checksum mismatch." in capsys.readouterr().out


def test_models_download_cli_supports_all_install(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli

    models = [
        SimpleNamespace(name="model-a"),
        SimpleNamespace(name="model-b"),
    ]
    monkeypatch.setattr(models_cli.catalog, "list_models", lambda **kwargs: models)
    monkeypatch.setattr(
        models_cli,
        "load_promoted_model_registry",
        lambda **kwargs: SimpleNamespace(models={}),
    )
    downloaded = []

    def fake_download(name, overwrite=False, paths=None):
        downloaded.append(name)
        archive = tmp_path / f"{name}.lisai.zip"
        return SimpleNamespace(
            name=name,
            archive_path=archive,
            archive_sha256="a" * 64,
            status="downloaded",
        )

    monkeypatch.setattr(models_cli, "download_model", fake_download)
    installed = []
    monkeypatch.setattr(
        models_cli,
        "install_model_archive",
        lambda path, **kwargs: installed.append(path.name)
        or SimpleNamespace(
            model=SimpleNamespace(
                manifest=SimpleNamespace(name=path.name.removesuffix(".lisai.zip")),
                model_dir=tmp_path / "models" / path.stem,
            )
        ),
    )

    assert models_cli.main(["download", "--all", "--install"]) == 0
    assert downloaded == ["model-a", "model-b"]
    assert installed == ["model-a.lisai.zip", "model-b.lisai.zip"]
    output = capsys.readouterr().out
    assert "Installed model: model-a" in output
    assert "Installed model: model-b" in output


def test_models_download_cli_all_install_skips_already_installed(monkeypatch, capsys):
    from types import SimpleNamespace
    import lisai.promoted_models.cli as models_cli

    monkeypatch.setattr(
        models_cli.catalog,
        "list_models",
        lambda **kwargs: [SimpleNamespace(name="model-a"), SimpleNamespace(name="model-b")],
    )
    monkeypatch.setattr(
        models_cli,
        "load_promoted_model_registry",
        lambda **kwargs: SimpleNamespace(models={"model-a": object()}),
    )
    downloaded = []
    monkeypatch.setattr(
        models_cli,
        "download_model",
        lambda name, overwrite=False, **kwargs: downloaded.append(name)
        or SimpleNamespace(
            name=name,
            archive_path=Path(f"{name}.lisai.zip"),
            archive_sha256="a" * 64,
            status="downloaded",
        ),
    )
    monkeypatch.setattr(
        models_cli,
        "install_model_archive",
        lambda path, **kwargs: SimpleNamespace(
            model=SimpleNamespace(
                manifest=SimpleNamespace(name="model-b"),
                model_dir=Path("models/model-b"),
            )
        ),
    )

    assert models_cli.main(["download", "--all", "--install"]) == 0
    assert downloaded == ["model-b"]
    assert "Model already installed: model-a" in capsys.readouterr().out
