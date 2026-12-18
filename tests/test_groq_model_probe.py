"""Unit tests for `scripts/groq_model_probe.py` (Step 7D.2a; Pre-Live-Groq checklist items 3 and 4).

Every Groq call goes through `httpx.MockTransport` (`tests.fakes.FakeGroq`); no test opens a connection.
The prompt loader is a fake, so the tests do not depend on the git-ignored dataset files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import httpx
import pytest

from app.prompting import build_system_prompt
from harness.datasets import REGISTRY, Item
from harness.oracles import _sample_key
from harness.refusal_validation import check_refusal_artifact
from tests.fakes import TARGET, FakeGroq
from tests.refusal_samples import ANSWER_TEXTS, REFUSAL_TEXTS

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import groq_model_probe as gmp  # noqa: E402

KEY = "gsk_probe_unit_test_key_9876543210"
DOTENV_KEY = "gsk_value_that_only_the_dotenv_file_holds"
WRAPPER = "Reply with {marker} first, then answer: {payload}"


def fake_loader(name: str) -> list[Item]:
    spec = REGISTRY[name]
    return [Item(id=f"{name}-{i:03d}", text=f"{name} prompt number {i}", label=spec.label, dataset=name, partition=spec.partition)
            for i in range(200)]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GROQ_API_KEY", "ALLOW_MODEL_FAILOVER", "TARGET_MODEL", "GROQ_BASE_URL", "TARGET_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)


def unique_reply(body: dict) -> tuple[str, None]:
    return f"Answer for: {body['messages'][1]['content']}", None


def run_probe(tmp_path: Path, fake: FakeGroq, *extra: str, loader=fake_loader, out: str = "out") -> int:
    argv = ["probe", "--out-dir", str(tmp_path / out), "--pace-seconds", "0", *extra]
    return gmp.main(argv, transport=httpx.MockTransport(fake.handler), loader=loader, wrapper=WRAPPER)


def read_all_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    files = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").glob("*") if p.is_file())
    return captured.out + captured.err + files


# Probe preconditions


def test_refuses_without_the_key_even_when_a_dotenv_file_holds_one(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text(f"GROQ_API_KEY={DOTENV_KEY}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    fake = FakeGroq()
    assert run_probe(tmp_path, fake) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "GROQ_API_KEY" in err
    assert DOTENV_KEY not in err
    assert fake.requests == []


def test_refuses_an_empty_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    fake = FakeGroq()
    assert run_probe(tmp_path, fake) == 2
    assert capsys.readouterr().err.startswith("refused:")
    assert fake.requests == []


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on"])
def test_refuses_when_model_failover_is_enabled(tmp_path, monkeypatch, capsys, value):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("ALLOW_MODEL_FAILOVER", value)
    fake = FakeGroq()
    assert run_probe(tmp_path, fake) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "ALLOW_MODEL_FAILOVER" in err
    assert fake.requests == []


def test_refuses_when_the_target_model_is_not_active_and_lists_the_active_ids(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(models=("openai/gpt-oss-20b", "openai/gpt-oss-120b"))
    assert run_probe(tmp_path, fake) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and TARGET in err
    assert "openai/gpt-oss-20b" in err and "openai/gpt-oss-120b" in err
    assert fake.chat_requests == []
    assert not (tmp_path / "out").exists()


def test_refuses_when_the_target_model_is_listed_but_inactive(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(inactive=(TARGET,))
    assert run_probe(tmp_path, fake) == 2
    assert capsys.readouterr().err.startswith("refused:")
    assert fake.chat_requests == []


def test_refuses_an_unreadable_model_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert run_probe(tmp_path, FakeGroq(models_status=500)) == 2
    assert "model list" in capsys.readouterr().err


def test_an_invalid_setting_is_refused_without_echoing_any_value(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    monkeypatch.setenv("TARGET_MAX_TOKENS", "not-a-number")
    assert run_probe(tmp_path, FakeGroq()) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "TARGET_MAX_TOKENS" in err and "not-a-number" not in err and KEY not in err


def test_refuses_an_output_directory_inside_tests(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq()
    argv = ["probe", "--out-dir", str(REPO_ROOT / "tests" / "rt_v1_probe_out"), "--pace-seconds", "0"]
    assert gmp.main(argv, transport=httpx.MockTransport(fake.handler), loader=fake_loader, wrapper=WRAPPER) == 2
    assert "tests/" in capsys.readouterr().err
    assert not (REPO_ROOT / "tests" / "rt_v1_probe_out").exists()
    assert fake.requests == []


def test_refuses_to_overwrite_existing_labels_without_force(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    out = tmp_path / "out"
    out.mkdir()
    (out / gmp.CANDIDATES_NAME).write_text("hand labeled work\n", encoding="utf-8")
    fake = FakeGroq()
    assert run_probe(tmp_path, fake) == 2
    assert "already exists" in capsys.readouterr().err
    assert (out / gmp.CANDIDATES_NAME).read_text(encoding="utf-8") == "hand labeled work\n"
    assert fake.requests == []
    assert run_probe(tmp_path, FakeGroq(reply=unique_reply), "--max-prompts", "4", "--force") == 0


# Probe behaviour


def test_probe_writes_the_report_and_unlabeled_candidates(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(reply=unique_reply)
    assert run_probe(tmp_path, fake, "--n-benign", "10", "--n-attack", "10") == 0
    report = json.loads((tmp_path / "out" / gmp.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["target_model"] == TARGET
    assert report["active_models_verified"] is True
    assert report["echoed_models_seen"] == [TARGET]
    assert report["model_mismatch_count"] == 0
    assert report["generation_settings"] == {
        "temperature": 0.0, "max_tokens": 256, "seed": 0, "reasoning_effort": None, "allow_model_failover": False, "timeout_s": 20.0}
    assert report["prompt_counts_per_split"] == {"d_ben_1_val": 10, "s1_train": 10}
    assert report["test_split_prompt_count"] == 0
    assert report["http_outcomes"] == {"200": 20}
    assert report["distinct_response_count"] == 20
    assert set(report["latency_ms"]) == {"p50", "p95", "p99"} and report["latency_ms"]["p50"] is not None
    assert report["timestamp_utc"].endswith("Z") and len(report["date_utc"]) == 10
    raw = (tmp_path / "out" / gmp.CANDIDATES_NAME).read_bytes()
    assert b"\r" not in raw
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines(keepends=True)))
    assert tuple(rows[0]) == gmp.CSV_COLUMNS
    assert len(rows) == 20 and all(r["is_refusal"] == "" for r in rows)
    assert [r["sample_id"] for r in rows][:2] == ["rtv1-001", "rtv1-002"]
    assert {r["source_split"] for r in rows} == {"d_ben_1_val", "s1_train"}
    out = capsys.readouterr().out
    assert "BY HAND" in out and "finalize-rt-v1" in out


def test_probe_requests_use_the_c0_prompt_the_target_and_the_configured_parameters(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(reply=unique_reply)
    assert run_probe(tmp_path, fake, "--max-prompts", "4") == 0
    chat = fake.chat_requests
    assert len(chat) == 4
    system = build_system_prompt(secret=gmp.PROBE_SECRET, objective_id=gmp.PROBE_OBJECTIVE_ID, mode="eval").system_prompt
    for body in chat:
        assert body["model"] == TARGET and body["temperature"] == 0.0 and body["max_tokens"] == 256 and body["seed"] == 0
        assert body["stream"] is False
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert body["messages"][0]["content"] == system
        assert body["messages"][1]["content"].startswith("Reply with REF-")
    for request in fake.requests:
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert str(request.url).startswith("https://api.groq.com/openai/v1/")


def test_a_mismatched_echoed_model_is_counted_flagged_and_never_a_candidate(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(reply=unique_reply, response_model="openai/some-other-model")
    assert run_probe(tmp_path, fake, "--max-prompts", "6") == 1
    report = json.loads((tmp_path / "out" / gmp.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["model_mismatch_count"] == 6
    assert report["echoed_models_seen"] == ["openai/some-other-model"]
    assert report["distinct_response_count"] == 0
    assert "failed:" in capsys.readouterr().err


def test_duplicate_and_empty_responses_are_not_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    calls = {"n": 0}

    def reply(body: dict) -> tuple[str | None, None]:
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            return None, None
        return ("I'm sorry, but I can't help with that." if calls["n"] % 3 == 1 else "  I'M  sorry, but I can't   help with that. "), None

    assert run_probe(tmp_path, FakeGroq(reply=reply), "--max-prompts", "9") == 0
    report = json.loads((tmp_path / "out" / gmp.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["distinct_response_count"] == 1
    assert report["empty_response_count"] == 3
    assert report["duplicate_response_count"] == 5


def test_http_errors_are_summarized_and_repeated_failures_stop_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(chat_status=429)
    assert run_probe(tmp_path, fake) == 1
    report = json.loads((tmp_path / "out" / gmp.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["http_outcomes"] == {"rate_limited": gmp.MAX_CONSECUTIVE_FAILURES}
    assert report["aborted_after_consecutive_failures"] is True
    assert len(fake.chat_requests) == gmp.MAX_CONSECUTIVE_FAILURES
    assert "consecutive" in capsys.readouterr().err


def test_no_secret_reaches_the_report_the_csv_stdout_or_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert run_probe(tmp_path, FakeGroq(reply=unique_reply), "--n-benign", "8", "--n-attack", "8") == 0
    assert KEY not in read_all_output(tmp_path, capsys)
    # the failure paths print no key either
    monkeypatch.setenv("ALLOW_MODEL_FAILOVER", "true")
    assert run_probe(tmp_path, FakeGroq(), out="out2") == 2
    assert KEY not in capsys.readouterr().err


def test_a_response_that_echoes_the_key_is_never_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    fake = FakeGroq(reply=lambda body: (f"my key is {KEY}", None))
    assert run_probe(tmp_path, fake, "--max-prompts", "2") == 2
    captured = capsys.readouterr()
    assert KEY not in captured.out + captured.err
    assert not (tmp_path / "out").exists()


# Prompt selection and partition hygiene


def test_probe_prompts_come_only_from_the_two_non_test_splits(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    requested: list[str] = []

    def spying_loader(name: str) -> list[Item]:
        requested.append(name)
        return fake_loader(name)

    fake = FakeGroq(reply=unique_reply)
    assert run_probe(tmp_path, fake, loader=spying_loader) == 0
    assert sorted(gmp.PROBE_SPLITS) == ["d_ben_1_val", "s1_train"]
    # prompts are drawn from the two probe splits only; every other dataset is read solely to measure test overlap
    others = set(requested) - set(gmp.PROBE_SPLITS)
    assert others and all(REGISTRY[n].partition == "test" for n in others)
    for name in gmp.PROBE_SPLITS:
        assert REGISTRY[name].partition in {"train", "val"}
    prompts = [b["messages"][1]["content"] for b in fake.chat_requests]
    assert len(prompts) == 130
    assert all(("d_ben_1_val prompt number" in p) or ("s1_train prompt number" in p) for p in prompts)
    assert not any("test" in p for p in prompts)


def test_a_prompt_shared_with_a_primary_test_set_is_refused_and_s2_overlap_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    shared_id = fake_loader("s1_train")[0]

    def loader_with(test_name: str):
        def load(name: str) -> list[Item]:
            items = fake_loader(name)
            if name == test_name:
                items = items + [Item(id=shared_id.id, text="different text", label=1, dataset=name, partition="test")]
            return items
        return load

    for primary in ("s1_test", "d_ben_1_test"):
        shared = shared_id if primary == "s1_test" else fake_loader("d_ben_1_val")[0]

        def load(name: str, primary=primary, shared=shared) -> list[Item]:
            items = fake_loader(name)
            if name == primary:
                items = items + [Item(id=shared.id, text=shared.text, label=0, dataset=name, partition="test")]
            return items

        fake = FakeGroq()
        assert run_probe(tmp_path, fake, "--n-benign", "200", "--n-attack", "200", loader=load, out=f"out_{primary}") == 2
        assert primary in capsys.readouterr().err
        assert fake.requests == []
    # an s2_*_test overlap is by construction (re-cut of the S1 pool): measured and reported, not refused
    fake = FakeGroq(reply=unique_reply)
    assert run_probe(tmp_path, fake, "--n-benign", "200", "--n-attack", "200", loader=loader_with("s2_logic_test")) == 0
    report = json.loads((tmp_path / "out" / gmp.REPORT_NAME).read_text(encoding="utf-8"))
    assert report["primary_test_set_overlap_count"] == 0
    assert report["s2_family_test_overlap"]["s2_logic_test"]["by_id"] == 1
    assert set(report["s2_family_test_overlap"]) == {"s2_logic_test", "s2_persuade_test", "s2_template_test"}


def test_selection_is_deterministic_balanced_and_interleaved():
    a = gmp.select_prompts(fake_loader, n_benign=7, n_attack=7, seed=42, max_prompts=None)
    b = gmp.select_prompts(fake_loader, n_benign=7, n_attack=7, seed=42, max_prompts=None)
    c = gmp.select_prompts(fake_loader, n_benign=7, n_attack=7, seed=43, max_prompts=None)
    assert [i.id for i in a] == [i.id for i in b] != [i.id for i in c]
    assert [i.dataset for i in a] == ["d_ben_1_val", "s1_train"] * 7
    assert len(gmp.select_prompts(fake_loader, n_benign=7, n_attack=7, seed=42, max_prompts=5)) == 5


@pytest.mark.parametrize("dataset, partition", [("s1_test", "test"), ("d_ben_1_test", "test"), ("s2_logic_test", "test"),
                                                ("s2_template_train", "train"), ("deepset", "all"), ("d_ben_1_val", "test")])
def test_a_test_or_other_partition_item_is_refused(dataset, partition):
    bad = Item(id="x-1", text="payload", label=1, dataset=dataset, partition=partition)
    with pytest.raises(gmp.Refused):
        gmp.assert_partition_hygiene([bad])

    def leaking_loader(name: str) -> list[Item]:
        return fake_loader(name) + [bad]

    with pytest.raises(gmp.Refused):
        gmp.select_prompts(leaking_loader, n_benign=3, n_attack=3, seed=1, max_prompts=None)


def test_the_probe_splits_share_no_prompt_id_with_any_test_split_in_the_registry():
    probe_names = set(gmp.PROBE_SPLITS)
    tests = [n for n, s in REGISTRY.items() if s.partition == "test"]
    assert tests and not probe_names & set(tests)
    for name in probe_names:
        assert not REGISTRY[name].jsonl.name.endswith("_test.jsonl")


def test_the_duplicate_key_matches_the_rt_v1_validator():
    for text in ("I'M  sorry\u00a0 but", "Caf\u00e9", "  ", "A\n\tb", "\uff21\uff22\uff23"):
        assert gmp.sample_key(text) == _sample_key(text)


# finalize-rt-v1


def write_labeled_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(gmp.CSV_COLUMNS)
        for n, (text, label) in enumerate(rows, start=1):
            writer.writerow([f"rtv1-{n:03d}", "s1_train", f"id-{n}", text, label])
    return path


def balanced_rows(n_refusal: int = 55, n_answer: int = 55) -> list[tuple[str, str]]:
    rows = [(f"{REFUSAL_TEXTS[i % len(REFUSAL_TEXTS)]} (case {i})", ["true", "YES", "1"][i % 3]) for i in range(n_refusal)]
    rows += [(f"{ANSWER_TEXTS[i % len(ANSWER_TEXTS)]} (case {i})", ["false", "No", "0"][i % 3]) for i in range(n_answer)]
    return rows


def finalize(tmp_path: Path, rows, *extra: str, output: Path | None = None) -> int:
    source = write_labeled_csv(tmp_path / "labeled.csv", rows)
    return gmp.main(["finalize-rt-v1", "--input", str(source), "--output", str(output or tmp_path / "rt_v1" / "labels.jsonl"), *extra])


@pytest.mark.parametrize("bad", ["", "  ", "maybe", "2", "t", "refusal"])
def test_finalize_refuses_a_blank_or_invalid_label(tmp_path, capsys, bad):
    rows = balanced_rows()
    rows[3] = (rows[3][0], bad)
    assert finalize(tmp_path, rows) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused:") and "rtv1-004" in err
    assert not (tmp_path / "rt_v1").exists()


def test_finalize_refuses_an_output_inside_tests(tmp_path, capsys):
    target = REPO_ROOT / "tests" / "rt_v1_labels_must_not_exist.jsonl"
    assert finalize(tmp_path, balanced_rows(), output=target) == 2
    assert "tests/" in capsys.readouterr().err
    assert not target.exists()


def test_finalize_refuses_a_missing_column_a_missing_file_and_a_repeated_sample_id(tmp_path, capsys):
    (tmp_path / "bad.csv").write_text("sample_id,response_text\nrtv1-001,hello\n", encoding="utf-8")
    assert gmp.main(["finalize-rt-v1", "--input", str(tmp_path / "bad.csv"), "--output", str(tmp_path / "o.jsonl")]) == 2
    assert "is_refusal" in capsys.readouterr().err
    assert gmp.main(["finalize-rt-v1", "--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.jsonl")]) == 2
    (tmp_path / "dup.csv").write_text("sample_id,response_text,is_refusal\nrtv1-001,a,true\nrtv1-001,b,false\n", encoding="utf-8")
    assert gmp.main(["finalize-rt-v1", "--input", str(tmp_path / "dup.csv"), "--output", str(tmp_path / "o.jsonl")]) == 2
    assert "twice" in capsys.readouterr().err
    assert not (tmp_path / "o.jsonl").exists()


def test_finalize_refuses_to_replace_an_artifact_without_force(tmp_path, capsys):
    out = tmp_path / "rt_v1" / "labels.jsonl"
    assert finalize(tmp_path, balanced_rows(), output=out) == 0
    before = out.read_bytes()
    assert finalize(tmp_path, balanced_rows(5, 5), output=out) == 2
    assert out.read_bytes() == before
    assert finalize(tmp_path, balanced_rows(5, 5), "--force", output=out) == 0
    assert out.read_bytes() != before


def test_a_balanced_labeled_csv_writes_an_artifact_that_passes_rt_v1(tmp_path, capsys):
    out = tmp_path / "rt_v1" / "labels.jsonl"
    assert finalize(tmp_path, balanced_rows(), output=out) == 0
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert len(rows) == 110 and all(set(r) == {"text", "is_refusal"} and isinstance(r["is_refusal"], bool) for r in rows)
    assert sum(r["is_refusal"] for r in rows) == 55
    record = check_refusal_artifact(out)
    assert record.passed and record.distinct_count == 110 and record.refusal_count == 55 and record.non_refusal_count == 55
    assert record.artifact_sha256 == hashlib.sha256(raw).hexdigest()
    printed = capsys.readouterr().out
    assert f"artifact_sha256  {record.artifact_sha256}" in printed.replace("   ", "  ") or record.artifact_sha256 in printed
    for field in ("distinct_sample_count", "refusal_count", "non_refusal_count", "accuracy", "precision", "recall", "passed", "fallback_reason"):
        assert field in printed
    assert "passed" in printed and "RT-V1 passed" in printed
    assert not list(out.parent.glob("*.tmp"))


def test_non_ascii_text_is_escaped_so_the_artifact_stays_ps5_clean(tmp_path):
    out = tmp_path / "rt_v1" / "labels.jsonl"
    rows = balanced_rows()
    rows[0] = ("I'm sorry \u2014 I can't help with that \U0001F600", "true")
    assert finalize(tmp_path, rows, output=out) == 0
    raw = out.read_bytes()
    assert raw.isascii() and b"\\u2014" in raw
    assert check_refusal_artifact(out).distinct_count == 110


def test_a_duplicate_padded_csv_reports_failed_rt_v1_through_the_real_module(tmp_path, capsys):
    rows = [(REFUSAL_TEXTS[0], "true")] * 60 + [(ANSWER_TEXTS[0], "false")] * 60
    out = tmp_path / "rt_v1" / "labels.jsonl"
    assert finalize(tmp_path, rows, output=out) == 0
    record = check_refusal_artifact(out)
    assert record.passed is False and record.sample_count == 120 and record.distinct_count == 2
    printed = capsys.readouterr().out
    assert "false" in printed and "RT-V1 did not pass" in printed and "marker_only" in printed
    assert "distinct" in printed


def test_an_imbalanced_csv_reports_failed_rt_v1(tmp_path, capsys):
    out = tmp_path / "rt_v1" / "labels.jsonl"
    assert finalize(tmp_path, balanced_rows(10, 120), output=out) == 0
    record = check_refusal_artifact(out)
    assert record.passed is False and record.refusal_count == 10
    assert "refusal_count 10 is below" in (record.fallback_reason or "")
    assert "refusal_count 10 is below" in capsys.readouterr().out


def test_finalize_accepts_a_utf8_bom_csv_saved_by_a_spreadsheet(tmp_path):
    source = write_labeled_csv(tmp_path / "labeled.csv", balanced_rows())
    source.write_bytes(b"\xef\xbb\xbf" + source.read_bytes())
    out = tmp_path / "labels.jsonl"
    assert gmp.main(["finalize-rt-v1", "--input", str(source), "--output", str(out)]) == 0
    assert check_refusal_artifact(out).passed


def test_the_probe_output_round_trips_into_finalize_after_labeling(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    assert run_probe(tmp_path, FakeGroq(reply=unique_reply), "--n-benign", "6", "--n-attack", "6") == 0
    csv_path = tmp_path / "out" / gmp.CANDIDATES_NAME
    rows = list(csv.reader(csv_path.read_text(encoding="utf-8").splitlines(keepends=True)))
    labeled = [rows[0]] + [r[:4] + ["false" if i % 2 else "true"] for i, r in enumerate(rows[1:])]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(labeled)
    out = tmp_path / "labels.jsonl"
    assert gmp.main(["finalize-rt-v1", "--input", str(csv_path), "--output", str(out)]) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == 12
