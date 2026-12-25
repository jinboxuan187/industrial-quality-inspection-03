"""Local-only workbench. Prefer an already healthy service, and never open a different website."""

from __future__ import annotations
import argparse, json, os, socket, threading, time, urllib.request, webbrowser
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/wo03/health", timeout=0.65) as r:
            obj = json.load(r)
            return (
                obj.get("scope") == "verification"
                and obj.get("equipment_release") is False
                and "local_resources" in obj
            )
    except (OSError, ValueError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Load API, show resource status, then exit"
    )
    args = parser.parse_args()
    os.chdir(BASE)
    if not 1 <= args.port <= 65535:
        parser.error("端口必须是 1 至 65535 的整数")
    for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env, "4")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE / "runtime/yolo"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from backend.main import app
    from backend.diagnosis import health
    import uvicorn

    if args.check:
        print(json.dumps(health(), indent=2, ensure_ascii=False))
        return
    address = f"http://127.0.0.1:{args.port}/wo03/"
    print("工作台", address, flush=True)
    if healthy(args.port):
        if not args.no_browser:
            webbrowser.open(address)
        print("该端口已有质检服务。如需启动另一份，请指定不同 --port。")
        return
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", args.port))
        except OSError:
            parser.error("端口已被占用，请换用其他本机端口。")

    def show():
        for _ in range(120):
            if healthy(args.port):
                webbrowser.open(address)
                return
            time.sleep(0.25)

    if not args.no_browser:
        threading.Thread(target=show, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
