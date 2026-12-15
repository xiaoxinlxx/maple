"""test_c369_sync_token_network.py —— C-369：sync_github token 持久化到 GH_PAT + 网络错误不误判失效

对照：
  * `tools/sync_github.py`（`load_token` / `save_token` / `_set_user_env` / `api` / `main`）；
  * AGENTS §4.6「凭据不入库」—— token 只进 `.secrets/github_token` 与 Windows 用户级环境变量
    `GH_PAT`，不得打印明文、不得出现在命令行参数里。

覆盖：
  A. 错误分类：`_is_auth_message`；`api()` 对 rc!=0 / 非 JSON / Bad credentials / 其它 message 的异常类型。
  B. `main()` 行为：网络错误 → 退出码 3、不清空 token 文件、不弹记事本；鉴权失效 → 才触发重输。
  C. `load_token()`：环境变量 GH_PAT 优先于 `.secrets/github_token`。
  D. `save_token()`：同时写文件与用户级环境变量（PowerShell `[Environment]::SetEnvironmentVariable(...,'User')`），
     token 经子进程 env 传递、不出现在命令行/标准输出；提示重启终端/IDE。
  E. 静态约束：源码里确实使用 `SetEnvironmentVariable` + `'User'`，且 save_token 不打印 token。

全部离线（subprocess 全部打桩，不碰网络、不写真实用户环境变量）。

运行：`.venv/Scripts/python.exe -m unittest tests.test_c369_sync_token_network -v`
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_sync():
    path = os.path.join(ROOT, "tools", "sync_github.py")
    spec = importlib.util.spec_from_file_location("sync_github_c369", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load_sync()
FAKE_TOK = "ghp_" + "A" * 36
NEW_TOK = "ghp_" + "B" * 36


def _proc(rc=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)


# ================================================================ A
class ErrorClassifyTest(unittest.TestCase):
    """A. 鉴权失效 vs 网络/超时 的异常类型必须分开。"""

    def test_a1_is_auth_message(self):
        for msg in ("Bad credentials", "Requires authentication",
                    "401 Unauthorized", "Invalid token", "Token expired"):
            self.assertTrue(S._is_auth_message(msg), msg)
        for msg in ("Not Found", "API rate limit exceeded", "Validation Failed", ""):
            self.assertFalse(S._is_auth_message(msg), msg)

    def test_a2_api_curl_failure_is_network_error(self):
        with mock.patch.object(S, "subprocess") as sp, mock.patch("time.sleep"):
            sp.run.return_value = _proc(rc=28, stderr="Operation timed out")
            with self.assertRaises(S.NetworkError) as cm:
                S.api("GET", "/user", FAKE_TOK)
        self.assertIn("网络请求失败 rc=28", str(cm.exception))
        self.assertNotIsInstance(cm.exception, S.TokenAuthError)

    def test_a3_api_bad_credentials_is_auth_error(self):
        with mock.patch.object(S, "subprocess") as sp:
            sp.run.return_value = _proc(rc=0, stdout=json.dumps({"message": "Bad credentials"}))
            with self.assertRaises(S.TokenAuthError):
                S.api("GET", "/user", FAKE_TOK)

    def test_a4_api_requires_authentication_is_auth_error(self):
        with mock.patch.object(S, "subprocess") as sp:
            sp.run.return_value = _proc(rc=0, stdout=json.dumps({"message": "Requires authentication"}))
            with self.assertRaises(S.TokenAuthError):
                S.api("GET", "/user", FAKE_TOK)

    def test_a5_api_other_message_stays_generic(self):
        with mock.patch.object(S, "subprocess") as sp:
            sp.run.return_value = _proc(rc=0, stdout=json.dumps({"message": "Not Found"}))
            with self.assertRaises(RuntimeError) as cm:
                S.api("GET", "/repos/x/y/git/ref/heads/main", FAKE_TOK)
        self.assertNotIsInstance(cm.exception, (S.TokenAuthError, S.NetworkError))
        self.assertIn("Not Found", str(cm.exception))

    def test_a6_api_non_json_body_is_network_error(self):
        with mock.patch.object(S, "subprocess") as sp:
            sp.run.return_value = _proc(rc=0, stdout="<html>proxy error</html>")
            with self.assertRaises(S.NetworkError):
                S.api("GET", "/user", FAKE_TOK)


# ================================================================ B
class MainTokenFlowTest(unittest.TestCase):
    """B. main() 的 token 校验分支：网络错误不得清 token / 弹窗重输。"""

    def test_b1_network_error_exits_without_prompt_or_clearing(self):
        with tempfile.TemporaryDirectory() as td:
            tok_file = os.path.join(td, "github_token")
            with open(tok_file, "w", encoding="utf-8") as fh:
                fh.write(FAKE_TOK)
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"GH_PAT": FAKE_TOK}, clear=False), \
                    mock.patch.object(sys, "argv", ["sync_github.py", "--dry-run"]), \
                    redirect_stdout(out), \
                    mock.patch.object(S, "subprocess") as sp, \
                    mock.patch.object(S, "prompt_token_via_notepad") as prompt, \
                    mock.patch.object(S, "TOKEN_FILE", tok_file), \
                    mock.patch("time.sleep"):
                sp.run.return_value = _proc(rc=28, stderr="Operation timed out")
                rc = S.main()
                env_after = os.environ.get("GH_PAT")
            self.assertEqual(rc, 3)
            self.assertIn("非 token 失效", out.getvalue())
            self.assertIn("未清空本地 token", out.getvalue())
            self.assertNotIn("记事本", out.getvalue(), "网络错误不得进入重输引导")
            prompt.assert_not_called()
            with open(tok_file, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), FAKE_TOK, "token 文件不得被清空/改写")
            self.assertEqual(env_after, FAKE_TOK, "环境变量 GH_PAT 不得被清空")

    def test_b2_unknown_error_also_does_not_prompt(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GH_PAT": FAKE_TOK}, clear=False), \
                mock.patch.object(sys, "argv", ["sync_github.py", "--dry-run"]), \
                redirect_stdout(out), \
                mock.patch.object(S, "verify_token", side_effect=ValueError("boom")), \
                mock.patch.object(S, "prompt_token_via_notepad") as prompt:
            rc = S.main()
        self.assertEqual(rc, 3)
        self.assertIn("非明确鉴权失效", out.getvalue())
        prompt.assert_not_called()

    def test_b3_auth_error_triggers_reprompt(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GH_PAT": FAKE_TOK}, clear=False), \
                mock.patch.object(sys, "argv", ["sync_github.py", "--dry-run"]), \
                redirect_stdout(out), \
                mock.patch.object(S, "verify_token",
                                  side_effect=S.TokenAuthError("GitHub 鉴权失效：Bad credentials")), \
                mock.patch.object(S, "prompt_token_via_notepad", return_value="") as prompt, \
                mock.patch.object(S.getpass, "getpass", return_value=""):
            rc = S.main()
        self.assertEqual(rc, 2, "鉴权失效进入重输，未拿到 token 退出 2")
        self.assertIn("鉴权失效", out.getvalue())
        prompt.assert_called_once()

    def test_b4_reads_gh_pat_env_and_uses_it(self):
        """main 走真实 api→/user：请求头里的 token 必须来自 GH_PAT。"""
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return _proc(rc=0, stdout=json.dumps({"login": "xiaoxinlxx"}))

        class _Stop(Exception):
            pass

        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GH_PAT": FAKE_TOK}, clear=False), \
                mock.patch.object(sys, "argv", ["sync_github.py", "--dry-run"]), \
                redirect_stdout(out), \
                mock.patch.object(S, "subprocess") as sp, \
                mock.patch.object(S, "TOKEN_FILE",
                                  os.path.join(ROOT, ".secrets", "_no_such_token_c369")), \
                mock.patch.object(S, "prompt_token_via_notepad") as prompt, \
                mock.patch.object(S, "write_log_index", side_effect=_Stop):
            sp.run.side_effect = fake_run
            with self.assertRaises(_Stop):
                S.main()
        txt = out.getvalue()
        self.assertIn("已读取本地 token（账号：xiaoxinlxx）", txt)
        self.assertIn("Authorization: Bearer " + FAKE_TOK, seen.get("cmd", []),
                      "必须从 GH_PAT 读取 token")
        prompt.assert_not_called()

    def test_b5_init_token_network_error_does_not_save(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GH_PAT": ""}, clear=False), \
                mock.patch.object(sys, "argv", ["sync_github.py", "--init-token"]), \
                redirect_stdout(out), \
                mock.patch.object(S, "prompt_token_via_notepad", return_value=NEW_TOK), \
                mock.patch.object(S, "verify_token",
                                  side_effect=S.NetworkError("网络请求失败 rc=28: timeout")), \
                mock.patch.object(S, "save_token") as save:
            rc = S.main()
        self.assertEqual(rc, 3)
        self.assertIn("网络/超时导致无法校验 token（未保存）", out.getvalue())
        save.assert_not_called()

    def test_b6_init_token_auth_error_does_not_save(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GH_PAT": ""}, clear=False), \
                mock.patch.object(sys, "argv", ["sync_github.py", "--init-token"]), \
                redirect_stdout(out), \
                mock.patch.object(S, "prompt_token_via_notepad", return_value=NEW_TOK), \
                mock.patch.object(S, "verify_token",
                                  side_effect=S.TokenAuthError("GitHub 鉴权失效：Bad credentials")), \
                mock.patch.object(S, "save_token") as save:
            rc = S.main()
        self.assertEqual(rc, 3)
        self.assertIn("鉴权失败", out.getvalue())
        self.assertIn("未保存该 token", out.getvalue())
        save.assert_not_called()


# ================================================================ C / D
class TokenPersistTest(unittest.TestCase):
    """C. load_token 优先级；D. save_token 同步写 GH_PAT（离线桩）。"""

    def test_c1_env_gh_pat_wins_over_file(self):
        with tempfile.TemporaryDirectory() as td:
            tf = os.path.join(td, "github_token")
            with open(tf, "w", encoding="utf-8") as fh:
                fh.write("file-token")
            with mock.patch.object(S, "TOKEN_FILE", tf), \
                    mock.patch.dict(os.environ, {"GH_PAT": "env-token"}, clear=False):
                self.assertEqual(S.load_token(), "env-token")

    def test_c2_file_used_when_env_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tf = os.path.join(td, "github_token")
            with open(tf, "w", encoding="utf-8") as fh:
                fh.write("file-token")
            env = dict(os.environ)
            env.pop("GH_PAT", None)
            with mock.patch.object(S, "TOKEN_FILE", tf), mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(S.load_token(), "file-token")

    def test_d1_save_token_writes_file_and_user_env(self):
        calls = []

        def fake_run(cmd, **kw):
            calls.append((cmd, kw))
            return _proc(rc=0)

        with tempfile.TemporaryDirectory() as td:
            tf = os.path.join(td, "github_token")
            out = io.StringIO()
            with mock.patch.object(S, "TOKEN_FILE", tf), \
                    mock.patch.object(S, "subprocess") as sp, \
                    mock.patch.dict(os.environ, {}, clear=False):
                sp.run.side_effect = fake_run
                with redirect_stdout(out):
                    S.save_token("  " + FAKE_TOK + "  ")
                self.assertEqual(os.environ.get("GH_PAT"), FAKE_TOK,
                                 "save_token 后当前进程环境变量也应立即可用")
            with open(tf, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), FAKE_TOK, "token 应去空白后落盘")

        self.assertEqual(len(calls), 1, "应调用一次 PowerShell")
        cmd, kw = calls[0]
        self.assertEqual(os.path.basename(cmd[0]).lower(), "powershell.exe")
        joined = " ".join(cmd)
        self.assertIn("SetEnvironmentVariable", joined)
        self.assertIn("'GH_PAT'", joined)
        self.assertIn("'User'", joined)
        # token 不得出现在命令行参数 / 输出里（只能走子进程环境变量）
        self.assertNotIn(FAKE_TOK, joined)
        self.assertNotIn(FAKE_TOK, out.getvalue())
        self.assertEqual(kw.get("env", {}).get("MXD_SYNC_ENV_VAL"), FAKE_TOK)
        self.assertIn("重启终端/IDE", out.getvalue())

    def test_d2_save_token_env_failure_still_saves_file(self):
        with tempfile.TemporaryDirectory() as td:
            tf = os.path.join(td, "github_token")
            out = io.StringIO()
            with mock.patch.object(S, "TOKEN_FILE", tf), \
                    mock.patch.object(S, "subprocess") as sp, \
                    mock.patch.dict(os.environ, {}, clear=False):
                sp.run.return_value = _proc(rc=1, stderr="denied")
                with redirect_stdout(out):
                    S.save_token(FAKE_TOK)
            with open(tf, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), FAKE_TOK)
        txt = out.getvalue()
        self.assertIn("未写入 Windows 用户环境变量 GH_PAT", txt)
        self.assertIn("仅保存到 .secrets/github_token", txt)
        self.assertNotIn(FAKE_TOK, txt)


# ================================================================ E
class StaticGuardTest(unittest.TestCase):
    """E. 源码级约束：PowerShell 用户级写入 + 不得把 token 拼进命令行/打印。"""

    def test_e1_source_uses_user_level_setenv(self):
        with open(os.path.join(ROOT, "tools", "sync_github.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("[Environment]::SetEnvironmentVariable", src)
        self.assertIn("'User'", src)
        self.assertIn("MXD_SYNC_ENV_VAL", src, "token 必须经子进程 env 传递")
        self.assertIn("class TokenAuthError", src)
        self.assertIn("class NetworkError", src)

    def test_e2_verify_block_distinguishes_network(self):
        with open(os.path.join(ROOT, "tools", "sync_github.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("except TokenAuthError", src)
        self.assertIn("except NetworkError", src)
        self.assertIn("非 token 失效", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
