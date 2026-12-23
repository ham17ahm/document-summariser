from pathlib import Path

import pytest

from summarise_pdf import main


def test_simple_runner_lists_options_without_pdf(tmp_path, capsys):
    config = _write_mock_config(tmp_path)

    assert main(["--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert "Prompt sets (-p)" in out
    assert "Provider IDs (-m)" in out
    assert "claude, deepseek, gemini, gpt" in out


def test_simple_runner_writes_text_next_to_pdf(tmp_path, monkeypatch):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.7\n% placeholder\n")
    config = _write_mock_config(tmp_path)
    monkeypatch.setenv("DOCUMENT_SUMMARISER_OUTPUT_DIR", str(tmp_path / "runs"))

    exit_code = main([str(pdf), "--config", str(config)])

    assert exit_code == 0
    assert (tmp_path / "sample.txt").exists()


def test_simple_runner_uses_configured_final_text_directory(tmp_path, monkeypatch):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.7\n% placeholder\n")
    final_dir = tmp_path / "final"
    config = _write_mock_config(tmp_path, final_text_directory=final_dir)
    monkeypatch.setenv("DOCUMENT_SUMMARISER_OUTPUT_DIR", str(tmp_path / "runs"))

    exit_code = main([str(pdf), "--config", str(config)])

    assert exit_code == 0
    assert (final_dir / "sample.txt").exists()
    assert not (tmp_path / "sample.txt").exists()


@pytest.mark.parametrize("overwrite", [False, True])
def test_batch_preserves_same_named_summaries(tmp_path, overwrite, monkeypatch):
    monkeypatch.setenv("DOCUMENT_SUMMARISER_OUTPUT_DIR", str(tmp_path / "runs"))
    final = tmp_path / "final"
    final.mkdir()
    existing = final / "report.txt"
    existing.write_bytes(b"notes")
    config = _write_mock_config(tmp_path, final)
    args = ["--config", str(config)]
    if overwrite:
        args.append("--overwrite")
    for folder in ("a", "b"):
        pdf = tmp_path / folder / "report.pdf"
        pdf.parent.mkdir()
        pdf.write_bytes(b"%PDF-1.7\n")
        args.append(str(pdf))

    assert main(args) == 0
    assert (existing.read_bytes() == b"notes") == (not overwrite)
    assert (final / "report (1).txt").stat().st_size > 0
    assert (final / "report (2).txt").exists() == (not overwrite)


def test_final_text_protects_input_before_processing(tmp_path, capsys):
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.7\n")
    assert main([str(pdf), "--final-text", str(pdf), "--overwrite"]) == 1
    assert "--final-text must end in .txt" in capsys.readouterr().err
    assert pdf.read_bytes() == b"%PDF-1.7\n"


def test_custom_copy_preserves_existing_file_unless_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCUMENT_SUMMARISER_OUTPUT_DIR", str(tmp_path / "runs"))
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.7\n")
    custom = tmp_path / "custom.txt"
    custom.write_bytes(b"notes")
    args = [str(pdf), "--config", str(_write_mock_config(tmp_path)),
            "--no-publish-final", "--final-text", str(custom)]
    assert main(args) == 0
    assert custom.read_bytes() == b"notes"
    numbered = tmp_path / "custom (1).txt"
    assert numbered.stat().st_size > 0
    assert main([*args, "--overwrite"]) == 0
    assert custom.read_bytes() == numbered.read_bytes()
    assert not pdf.with_suffix(".txt").exists()


def _write_mock_config(tmp_path: Path, final_text_directory: Path | None = None) -> Path:
    config_path = tmp_path / "config.yaml"
    correction = Path("prompts/correction.prompt.txt").resolve()
    summarise = Path("prompts/sets/default/summarise.prompt.txt").resolve()
    consolidate = Path("prompts/sets/default/consolidate.prompt.txt").resolve()
    config_path.write_text(
        f"""
language:
  summary_language: ur

ocr:
  provider: mock

pipeline:
  correction_provider: gemini
  summarisers: [claude, gpt, gemini, deepseek]
  consolidator: claude
  min_summaries: 2

providers:
  claude:
    type: mock
    model: claude-test
  gpt:
    type: mock
    model: gpt-test
  gemini:
    type: mock
    model: gemini-test
  deepseek:
    type: mock
    model: deepseek-test

prompts:
  correction: {correction}
  summarise: {summarise}
  consolidate: {consolidate}

output:
  destination: {tmp_path / "runs"}
{f"  final_text_directory: {final_text_directory}" if final_text_directory else ""}

runtime:
  concurrency: 2
  retries: 1
""",
        encoding="utf-8",
    )
    return config_path
