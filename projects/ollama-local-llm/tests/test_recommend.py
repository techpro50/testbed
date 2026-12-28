from __future__ import annotations

from io import StringIO

from ollama_local_llm.recommend import (
    detect_vram_gb,
    format_recommendations,
    main,
    parse_nvidia_smi_memory,
    recommend,
)


def test_parse_nvidia_smi_memory_uses_largest_gpu() -> None:
    output = "8188\n24564\n"
    assert parse_nvidia_smi_memory(output) == 23.99


def test_parse_nvidia_smi_memory_handles_units_and_headers() -> None:
    output = "memory.total [MiB]\n8188 MiB\n"
    parsed = parse_nvidia_smi_memory(output)
    assert parsed is not None
    assert 7.9 < parsed < 8.1


def test_detect_vram_gb_uses_injected_runner() -> None:
    def runner(command: list[str] | tuple[str, ...]) -> str:
        assert command[0] == "nvidia-smi"
        return "8188\n"

    detected = detect_vram_gb(runner=runner)
    assert detected is not None
    assert 7.9 < detected < 8.1


def test_eight_gb_recommends_laptop_friendly_models() -> None:
    rows = recommend(8)
    names = {row.name for row in rows}
    assert "llama3.2:3b" in names
    assert "qwen2.5:7b-instruct-q4_K_M" in names
    assert "mistral:7b-instruct-q4_K_M" in names
    assert "deepseek-r1:7b" in names
    assert "nomic-embed-text" in names
    assert "qwen2.5:14b-instruct-q4_K_M" not in names
    assert "llama3.1:70b-instruct-q4_K_M" not in names

    qwen = next(row for row in rows if row.name == "qwen2.5:7b-instruct-q4_K_M")
    assert qwen.fits is True
    assert qwen.quantization == "Q4_K_M"
    assert qwen.num_ctx == 4096

    small = next(row for row in rows if row.name == "llama3.2:3b")
    assert small.num_ctx >= 8192


def test_four_gb_excludes_seven_b_models() -> None:
    names = {row.name for row in recommend(4)}
    assert "llama3.2:3b" in names
    assert "nomic-embed-text" in names
    assert "qwen2.5:7b-instruct-q4_K_M" not in names


def test_include_unfit_lists_large_models() -> None:
    rows = recommend(8, include_unfit=True)
    unfit = {row.name for row in rows if not row.fits}
    assert "qwen2.5:14b-instruct-q4_K_M" in unfit


def test_recommend_cli_json_with_explicit_vram() -> None:
    stdout = StringIO()
    code = main(["--vram-gb", "8", "--json"], stdout=stdout, stderr=StringIO())
    assert code == 0
    payload = stdout.getvalue()
    assert '"vram_gb": 8' in payload or '"vram_gb": 8.0' in payload
    assert "qwen2.5:7b-instruct-q4_K_M" in payload
    assert '"source": "flag"' in payload


def test_recommend_cli_defaults_to_detector_then_eight() -> None:
    stdout = StringIO()
    code = main([], stdout=stdout, detector=lambda: None)
    assert code == 0
    text = stdout.getvalue()
    assert "Source: default" in text
    assert "VRAM budget: 8.0 GiB" in text
    assert "nomic-embed-text" in text


def test_format_recommendations_includes_notes() -> None:
    text = format_recommendations(8, recommend(8))
    assert "headroom reserved" in text
    assert "Local embedding model" in text
