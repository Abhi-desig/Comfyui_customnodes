"""Tests for preflight.py: comfyctl's real-environment self-check.

No network, no GPU -- per the task brief. Anything that would otherwise hit
a real network (Slack) is exercised through an injected fake client; anything that talks to "ComfyUI" spins up a real, local FakeComfy
test server (127.0.0.1, an actual aiohttp app) exactly like test_cli.py's
end-to-end tests already do -- that's a real HTTP/WS round trip against a
process on the loopback interface, not a network dependency.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import yaml
from aiohttp import web

from comfy_controller import preflight
from comfy_controller.config import AppConfig
from comfy_controller.testing.fake_comfy import FakeComfy, FakeComfyState, Fault
from comfy_controller.testing.fake_judge import FakeJudge


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _workflow(tmp_path: Path, name: str = "wf.json", **extra_node_kwargs: Any) -> Path:
    path = tmp_path / name
    graph = {
        "3": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 20, "positive": ["6", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "hello"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x", "images": ["3", 0]}},
    }
    path.write_text(json.dumps(graph))
    return path


def _manifest(tmp_path: Path, wf: Path, name: str = "m.yaml") -> Path:
    manifest = tmp_path / name
    manifest.write_text(yaml.safe_dump([{"id": "a0", "workflow": str(wf), "inputs": {"brief": "a desk"}}]))
    return manifest


# --------------------------------------------------------------------- config


def test_check_config_pass_reports_secrets_without_values(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-super-secret")
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    cfg_path = _write_yaml(tmp_path / "cfg.yaml", {"judge_backend": "claude"})

    result, cfg = preflight.check_config(cfg_path)
    assert result.status is preflight.Status.PASS
    assert cfg is not None
    assert "sk-super-secret" not in result.detail
    assert "ANTHROPIC_API_KEY=set" in result.detail
    assert "SLACK_BOT_TOKEN=unset" in result.detail


def test_check_config_fail_when_claude_judge_has_no_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result, cfg = preflight.check_config(_write_yaml(tmp_path / "cfg.yaml", {"judge_backend": "claude"}))
    assert result.status is preflight.Status.FAIL
    assert "ANTHROPIC_API_KEY" in result.detail
    assert cfg is None


def test_check_config_fail_on_bad_config(tmp_path):
    cfg_path = _write_yaml(tmp_path / "cfg.yaml", {"judge_backend": "fake", "totally_unknown_field": 1})
    result, cfg = preflight.check_config(cfg_path)
    assert result.status is preflight.Status.FAIL
    assert cfg is None


# ------------------------------------------------------------------ guard log


def test_parse_guard_status_confirmed():
    text = "some noise\ncomfyui_guard_node: PATCH CONFIRMED -- guarded\nmore noise\n"
    assert preflight.parse_guard_status(text) == "confirmed"


def test_parse_guard_status_failed():
    text = "comfyui_guard_node: patch verification FAILED -- not guarded\n"
    assert preflight.parse_guard_status(text) == "failed"


def test_parse_guard_status_absent_when_no_markers():
    assert preflight.parse_guard_status("nothing relevant here\n") == "absent"


def test_parse_guard_status_last_line_wins():
    # An earlier failed boot followed by a later, successful (re)launch.
    text = "verification FAILED\n...\nPATCH CONFIRMED\n"
    assert preflight.parse_guard_status(text) == "confirmed"
    text2 = "PATCH CONFIRMED\n...\nNOT installed\n"
    assert preflight.parse_guard_status(text2) == "failed"


def test_check_guard_pass(tmp_path):
    log = tmp_path / "comfyui-latest.log"
    log.write_text("[launch_comfyui] guard node confirmed #16312 patch active\ncomfyui_guard_node: PATCH CONFIRMED\n")
    result = preflight.check_guard(log)
    assert result.status is preflight.Status.PASS


def test_check_guard_fail_when_log_missing(tmp_path):
    result = preflight.check_guard(tmp_path / "does-not-exist.log")
    assert result.status is preflight.Status.FAIL
    assert result.remediation


def test_check_guard_fail_when_explicit_failure(tmp_path):
    log = tmp_path / "comfyui-latest.log"
    log.write_text("comfyui_guard_node: NOT installed\n")
    result = preflight.check_guard(log)
    assert result.status is preflight.Status.FAIL


def test_check_guard_fail_when_no_markers_at_all(tmp_path):
    log = tmp_path / "comfyui-latest.log"
    log.write_text("ComfyUI started fine, nothing about the guard\n")
    result = preflight.check_guard(log)
    assert result.status is preflight.Status.FAIL


def test_resolve_comfyui_log_path_precedence(monkeypatch):
    monkeypatch.delenv("COMFYUI_LOG_DIR", raising=False)
    assert preflight.resolve_comfyui_log_path(None) == Path("/var/log/comfy-controller/comfyui-latest.log")
    monkeypatch.setenv("COMFYUI_LOG_DIR", "/custom/dir")
    assert preflight.resolve_comfyui_log_path(None) == Path("/custom/dir/comfyui-latest.log")
    assert preflight.resolve_comfyui_log_path("/explicit/path.log") == Path("/explicit/path.log")


# --------------------------------------------------------------- launch flags


def test_evaluate_launch_flags_ok():
    line = "python main.py --listen 127.0.0.1 --port 8188 --cache-none --disable-dynamic-vram --output-directory /x"
    assert preflight.evaluate_launch_flags(line) == []


def test_evaluate_launch_flags_flags_cache_ram():
    line = "python main.py --cache-ram --disable-dynamic-vram"
    problems = preflight.evaluate_launch_flags(line)
    assert any("cache-ram" in p for p in problems)


def test_evaluate_launch_flags_flags_missing_cache_none():
    line = "python main.py --disable-dynamic-vram"
    problems = preflight.evaluate_launch_flags(line)
    assert any("cache-none" in p for p in problems)


def test_evaluate_launch_flags_flags_missing_disable_dynamic_vram():
    line = "python main.py --cache-none"
    problems = preflight.evaluate_launch_flags(line)
    assert any("dynamic-vram" in p for p in problems)


async def test_launch_flags_read_from_system_stats_argv():
    import aiohttp

    good = ["main.py", "--cache-none", "--disable-dynamic-vram"]
    for argv, expected in [(good, preflight.Status.PASS), (["main.py"], preflight.Status.FAIL)]:
        fc = FakeComfy(FakeComfyState(argv=argv))
        base_url = await fc.start()
        try:
            async with aiohttp.ClientSession() as session:
                _, reported = await preflight.check_comfy_reachable(session, base_url)
        finally:
            await fc.stop()
        assert reported == argv
        assert preflight.check_launch_flags(reported).status is expected
    assert preflight.check_launch_flags(None).status is preflight.Status.FAIL



# -------------------------------------------------------------- models/nodes


def test_check_graph_against_object_info_all_ok():
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "good.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a free-text prompt, not an enum"}},
        "3": {"class_type": "SomeSampler", "inputs": {"link_input": ["1", 0]}},
    }
    object_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["good.safetensors", "other.safetensors"], {}]}}},
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {}]}}},
        "SomeSampler": {"input": {"required": {"link_input": ["IMAGE", {}]}}},
    }
    missing_nodes, missing_models = preflight.check_graph_against_object_info(graph, object_info)
    assert missing_nodes == []
    assert missing_models == []


def test_check_graph_against_object_info_missing_node_type():
    graph = {"1": {"class_type": "TotallyUnknownNode", "inputs": {}}}
    missing_nodes, missing_models = preflight.check_graph_against_object_info(graph, {})
    assert missing_nodes == ["TotallyUnknownNode"]
    assert missing_models == []


def test_check_graph_against_object_info_missing_model_value():
    graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "does_not_exist.safetensors"}}}
    object_info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors"], {}]}}},
    }
    missing_nodes, missing_models = preflight.check_graph_against_object_info(graph, object_info)
    assert missing_nodes == []
    assert "CheckpointLoaderSimple.ckpt_name='does_not_exist.safetensors'" in missing_models


async def _start_object_info_server(object_info: dict) -> tuple[web.AppRunner, str]:
    async def handler(request: web.Request) -> web.Response:
        return web.json_response(object_info)

    app = web.Application()
    app.router.add_get("/object_info", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


async def test_check_models_nodes_skips_without_manifest():
    import aiohttp

    async with aiohttp.ClientSession() as session:
        result = await preflight.check_models_nodes(session, "http://127.0.0.1:1", [])
    assert result.status is preflight.Status.SKIP


async def test_check_models_nodes_pass_and_fail_against_real_http_server(tmp_path):
    import aiohttp

    good_graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}}}
    object_info = {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["a.safetensors"], {}]}}}}
    runner, base_url = await _start_object_info_server(object_info)
    try:
        async with aiohttp.ClientSession() as session:
            ok = await preflight.check_models_nodes(session, base_url, [("wf.json", good_graph)])
            assert ok.status is preflight.Status.PASS

            bad_graph = {"1": {"class_type": "NoSuchNode", "inputs": {}}}
            fail = await preflight.check_models_nodes(session, base_url, [("wf.json", bad_graph)])
            assert fail.status is preflight.Status.FAIL
            assert "NoSuchNode" in fail.detail
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------- comfy up


async def test_check_comfy_reachable_pass_and_fail():
    import aiohttp

    fc = FakeComfy(FakeComfyState())
    base_url = await fc.start()
    try:
        async with aiohttp.ClientSession() as session:
            ok, _ = await preflight.check_comfy_reachable(session, base_url)
            assert ok.status is preflight.Status.PASS
            assert "comfyui_version" in ok.detail
    finally:
        await fc.stop()

    async with aiohttp.ClientSession() as session:
        fail, argv = await preflight.check_comfy_reachable(session, "http://127.0.0.1:1")
    assert fail.status is preflight.Status.FAIL
    assert argv is None


# --------------------------------------------------------------- disk space


def test_workflows_without_a_seed_to_change_are_named():
    save = {"9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}}}
    good = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}, **save}
    bad = {"1": {"class_type": "SomeCustomSampler", "inputs": {"seed": 1}}, **save}
    assert preflight.check_seeds([]).status is preflight.Status.SKIP
    assert preflight.check_seeds([("good.json", good)]).status is preflight.Status.PASS
    result = preflight.check_seeds([("good.json", good), ("bad.json", bad)])
    assert result.status is preflight.Status.WARN
    assert "bad.json" in result.detail and "good.json" not in result.detail


def test_rows_whose_prompt_has_nowhere_to_go_fail(tmp_path):
    """Every row made the workflow's own text, and only the log said so."""
    def workflow(name: str, title: str) -> str:
        path = tmp_path / name
        path.write_text(json.dumps({
            "1": {"class_type": "SomeCustomSampler", "inputs": {"text": ["2", 0]}},
            "2": {"class_type": "PrimitiveString", "inputs": {"value": "a desk"}, "_meta": {"title": title}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}},
        }))
        return str(path)

    rows = [
        {"id": "a", "workflow": workflow("unclear.json", "Text"), "inputs": {"prompt": "a chair"}},
        {"id": "b", "workflow": workflow("titled.json", "prompt"), "inputs": {"prompt": "a chair"}},
        {"id": "c", "workflow": workflow("brief.json", "Text"), "inputs": {"brief": "a desk"}},
    ]
    results: list[preflight.PreflightResult] = []
    preflight._load_workflows(str(_write_yaml(tmp_path / "m.yaml", rows)), AppConfig(), results)
    assert [(r.name, r.status) for r in results] == [("manifest_prompt", preflight.Status.FAIL)]
    assert "unclear.json" in results[0].detail
    assert "titled.json" not in results[0].detail and "brief.json" not in results[0].detail
    assert 'title every node that takes the prompt "prompt"' in results[0].remediation


def test_check_disk_space_pass_with_low_threshold(tmp_path):
    result = preflight.check_disk_space(str(tmp_path), 0.0)
    assert result.status is preflight.Status.PASS


def test_check_disk_space_fail_with_huge_threshold(tmp_path):
    result = preflight.check_disk_space(str(tmp_path), 10_000_000.0)
    assert result.status is preflight.Status.FAIL


def test_check_disk_space_fail_on_missing_path():
    result = preflight.check_disk_space("/no/such/path/at/all", 0.0)
    assert result.status is preflight.Status.FAIL


def test_check_disk_space_falls_back_to_cwd_when_unset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = preflight.check_disk_space(None, 0.0)
    assert result.status is preflight.Status.PASS
    assert "current directory" in result.detail


# --------------------------------------------------------------------- slack


class _FakeSlackClient:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self._response = response or {"team": "acme", "user": "comfyctl-bot"}
        self._error = error

    def auth_test(self):
        if self._error:
            raise self._error
        return self._response


async def test_check_slack_skips_when_notifier_is_console(tmp_path):
    from comfy_controller.config import AppConfig

    cfg = AppConfig.load(_write_yaml(tmp_path / "c.yaml", {"judge_backend": "fake"}))
    result = await preflight.check_slack(cfg)
    assert result.status is preflight.Status.SKIP


async def test_check_slack_pass_with_valid_token(tmp_path, monkeypatch):
    from comfy_controller.config import AppConfig

    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-fake")
    cfg = AppConfig.load(_write_yaml(tmp_path / "c.yaml", {"judge_backend": "fake", "notifier": "slack"}))
    result = await preflight.check_slack(cfg, client=_FakeSlackClient())
    assert result.status is preflight.Status.PASS
    assert "acme" in result.detail


async def test_check_slack_fail_with_invalid_token(tmp_path, monkeypatch):
    from comfy_controller.config import AppConfig

    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-fake")
    cfg = AppConfig.load(_write_yaml(tmp_path / "c.yaml", {"judge_backend": "fake", "notifier": "slack"}))
    result = await preflight.check_slack(cfg, client=_FakeSlackClient(error=RuntimeError("invalid_auth")))
    assert result.status is preflight.Status.FAIL


async def test_check_slack_warns_on_webhook_only_never_posts(tmp_path, monkeypatch):
    from comfy_controller.config import AppConfig

    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://hooks.slack.example/x")
    cfg = AppConfig.load(_write_yaml(tmp_path / "c.yaml", {"judge_backend": "fake", "notifier": "slack"}))
    result = await preflight.check_slack(cfg, client=None)
    assert result.status is preflight.Status.WARN


# ------------------------------------------------------------------ end-to-end


async def test_check_end_to_end_warns_without_manifest():
    # Not SKIP: with no manifest nothing tests the judge key, so it must not say "SAFE" silently.
    from comfy_controller.adapters.comfy_http import ComfyHTTP

    comfy = ComfyHTTP("http://127.0.0.1:1")
    judge = FakeJudge()
    result = await preflight.check_end_to_end(comfy, judge, None, None, 5.0)
    assert result.status is preflight.Status.WARN
    await comfy.close()


def test_check_heartbeat_dir_writes_nothing_and_fails_when_unwritable(tmp_path):
    hb = tmp_path / "missing" / ".comfy_supervisor" / "heartbeat"
    assert preflight.check_heartbeat_dir(str(hb)).status is preflight.Status.PASS
    assert preflight.check_heartbeat_dir("").status is preflight.Status.WARN  # turned off: not a green line
    assert not (tmp_path / "missing").exists()  # nothing created
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o555)
    try:
        result = preflight.check_heartbeat_dir(str(locked / "hb" / "heartbeat"))
        assert result.status is preflight.Status.FAIL and "install -d" in result.remediation
    finally:
        locked.chmod(0o755)


async def test_check_end_to_end_pass_against_real_fakecomfy(tmp_path):
    from comfy_controller.adapters.comfy_http import ComfyHTTP

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = FakeComfyState(output_dir=out_dir, step_delay=0.0)
    fc = FakeComfy(state)
    base_url = await fc.start()
    try:
        comfy = ComfyHTTP(base_url)
        wf = _workflow(tmp_path)
        graph = json.loads(wf.read_text())
        judge = FakeJudge()
        judge.queue_pass()
        result = await preflight.check_end_to_end(comfy, judge, (str(wf), graph), str(out_dir), 10.0)
        assert result.status is preflight.Status.PASS
        await comfy.close()
    finally:
        await fc.stop()


async def test_check_end_to_end_fails_when_judge_unavailable(tmp_path):
    from comfy_controller.adapters.comfy_http import ComfyHTTP

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = FakeComfyState(output_dir=out_dir, step_delay=0.0)
    fc = FakeComfy(state)
    base_url = await fc.start()
    try:
        comfy = ComfyHTTP(base_url)
        wf = _workflow(tmp_path)
        graph = json.loads(wf.read_text())
        judge = FakeJudge()
        judge.queue_unavailable("simulated 529")
        result = await preflight.check_end_to_end(comfy, judge, (str(wf), graph), str(out_dir), 10.0)
        assert result.status is preflight.Status.FAIL
        await comfy.close()
    finally:
        await fc.stop()


async def test_check_end_to_end_fails_when_comfyui_errors(tmp_path):
    from comfy_controller.adapters.comfy_http import ComfyHTTP

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = FakeComfyState(output_dir=out_dir, fault=Fault.NODE_ERROR, step_delay=0.0)
    fc = FakeComfy(state)
    base_url = await fc.start()
    try:
        comfy = ComfyHTTP(base_url)
        wf = _workflow(tmp_path)
        graph = json.loads(wf.read_text())
        judge = FakeJudge()
        result = await preflight.check_end_to_end(comfy, judge, (str(wf), graph), str(out_dir), 10.0)
        assert result.status is preflight.Status.FAIL
        await comfy.close()
    finally:
        await fc.stop()



# -------------------------------------------------------------------- exit code


def test_compute_exit_code_all_pass_is_zero():
    results = [preflight.PreflightResult("a", preflight.Status.PASS, "ok"), preflight.PreflightResult("b", preflight.Status.SKIP, "n/a")]
    assert preflight.compute_exit_code(results) == 0


def test_compute_exit_code_warn_only_is_two():
    results = [preflight.PreflightResult("a", preflight.Status.PASS, "ok"), preflight.PreflightResult("b", preflight.Status.WARN, "careful")]
    assert preflight.compute_exit_code(results) == 2


def test_compute_exit_code_any_fail_is_one():
    results = [
        preflight.PreflightResult("a", preflight.Status.WARN, "careful"),
        preflight.PreflightResult("b", preflight.Status.FAIL, "broken"),
    ]
    assert preflight.compute_exit_code(results) == 1


def test_render_report_contains_every_check_name():
    results = [preflight.PreflightResult("a", preflight.Status.PASS, "ok")]
    text = preflight.render_report(results)
    assert "a" in text
    assert "SAFE to start the night" in text


# ------------------------------------------------------------- full run() glue


async def test_run_reports_config_failure_and_stops(tmp_path):
    out = io.StringIO()
    code = await preflight.run(str(tmp_path / "missing.yaml"), out=out)
    assert code == 1
    assert "config" in out.getvalue()


async def test_run_fails_on_a_missing_rubric_even_with_quick(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cfg_path = _write_yaml(tmp_path / "cfg.yaml", {
        "comfy_base_url": "http://127.0.0.1:9", "rubric_path": str(tmp_path / "missing.yaml"),
    })
    out = io.StringIO()
    assert await preflight.run(str(cfg_path), quick=True, out=out) == 1
    assert "[FAIL]  judge" in out.getvalue()
    assert "missing.yaml" in out.getvalue()


def test_rows_without_a_brief_are_counted_before_the_night(tmp_path):
    wf = _workflow(tmp_path)
    manifest = _write_yaml(tmp_path / "m.yaml", [
        {"id": "with", "workflow": str(wf), "inputs": {"prompt": "a desk"}}, {"id": "without", "workflow": str(wf)},
    ])
    results = []
    preflight._load_workflows(str(manifest), AppConfig(), results)
    assert [(r.name, r.status) for r in results] == [("manifest_brief", preflight.Status.WARN)]
    assert "1 of 2" in results[0].detail and "'without'" in results[0].detail


async def test_run_quick_end_to_end_full_pipeline(tmp_path, monkeypatch):
    """A close-to-real run() against FakeComfy + judge_backend=fake, with
    --quick equivalent semantics disabled so end_to_end actually runs, and a
    manifest so every manifest-gated check gets exercised."""
    monkeypatch.setenv("COMFYCTL_ALLOW_FAKE_JUDGE", "1")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = FakeComfyState(output_dir=out_dir, step_delay=0.0, argv=["main.py", "--cache-none", "--disable-dynamic-vram"])
    fc = FakeComfy(state)
    base_url = await fc.start()
    try:
        wf = _workflow(tmp_path)
        manifest = _manifest(tmp_path, wf)
        cfg_path = _write_yaml(
            tmp_path / "cfg.yaml",
            {"judge_backend": "fake", "comfy_base_url": base_url, "comfy_output_dir": str(out_dir)},
        )
        log_path = tmp_path / "comfyui.log"
        log_path.write_text("comfyui_guard_node: PATCH CONFIRMED\n")

        out = io.StringIO()
        code = await preflight.run(
            str(cfg_path),
            manifest_path=str(manifest),
            quick=True,
            comfyui_log_file=str(log_path),
            min_free_gb=0.0,
            e2e_timeout_s=15.0,
            out=out,
        )
        text = out.getvalue()
        assert "[  OK]  guard_patch" in text
        assert "[  OK]  launch_flags" in text
        # The fake serves /object_info like real ComfyUI, so the graph's node types are found.
        assert "[  OK]  models_nodes" in text
        # --quick: no paid/e2e check should have run.
        assert "[SKIP]  end_to_end" in text
        assert "workflow_seed" in text
        assert code == 0
    finally:
        await fc.stop()


async def test_run_non_quick_runs_full_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYCTL_ALLOW_FAKE_JUDGE", "1")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = FakeComfyState(output_dir=out_dir, step_delay=0.0, argv=["main.py", "--cache-none", "--disable-dynamic-vram"])
    fc = FakeComfy(state)
    base_url = await fc.start()
    try:
        wf = _workflow(tmp_path)
        manifest = _manifest(tmp_path, wf)
        cfg_path = _write_yaml(
            tmp_path / "cfg.yaml",
            {"judge_backend": "fake", "comfy_base_url": base_url, "comfy_output_dir": str(out_dir)},
        )
        log_path = tmp_path / "comfyui.log"
        log_path.write_text("comfyui_guard_node: PATCH CONFIRMED\n")

        out = io.StringIO()
        code = await preflight.run(
            str(cfg_path),
            manifest_path=str(manifest),
            quick=False,
            comfyui_log_file=str(log_path),
            min_free_gb=0.0,
            e2e_timeout_s=15.0,
            out=out,
        )
        text = out.getvalue()
        assert "[  OK]  end_to_end" in text
        assert code == 0
    finally:
        await fc.stop()


