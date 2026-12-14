"""wecom_notify_test.py —— 企业微信播报手动验证入口（C-357）

用法：
  .venv\\Scripts\\python.exe tools/wecom_notify_test.py            # 发一条测试消息
  .venv\\Scripts\\python.exe tools/wecom_notify_test.py --dry-run  # 只打印 payload，不发
  .venv\\Scripts\\python.exe tools/wecom_notify_test.py --preview  # 附带现场截图
  .venv\\Scripts\\python.exe tools/wecom_notify_test.py --report   # 直接发一条"经验战报"
  .venv\\Scripts\\python.exe tools/wecom_notify_test.py --alert    # 直接发一条"测谎告警"（用当前遥测）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.wecom_notify import WecomNotifier, load_cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只打印 payload")
    ap.add_argument("--preview", action="store_true", help="附现场截图")
    ap.add_argument("--report", action="store_true", help="发经验战报")
    ap.add_argument("--alert", action="store_true", help="发测谎告警")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    wc = load_cfg(cfg)
    if not wc.get("webhook_url"):
        print("[错误] config.notify.wecom.webhook_url 为空，请先填企业微信机器人 Webhook")
        return 2

    sent = []

    def _post(payload):
        if args.dry_run:
            print("[dry-run] payload:", json.dumps(payload, ensure_ascii=False)[:400])
            return True
        print("[发送]", payload.get("msgtype"))
        sent.append(payload)

    n = WecomNotifier(cfg, ROOT, log=lambda m: print(m), post=_post)
    if args.preview:
        n.cfg["send_preview_image"] = True

    tele = n.read_telemetry() or {}
    if args.report:
        ok = n._post(n.md_payload(n.build_exp_report(tele)))
    elif args.alert:
        ok = n._post(n.md_payload(n.build_override_msg(tele)))
    else:
        ok = n.send_test()
    print("结果:", "成功" if ok else "失败", f"enabled={wc.get('enabled')} url={'已配置' if wc.get('webhook_url') else '空'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
