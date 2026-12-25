"""Test the file-only dashboard and optionally isolated loopback inference in Edge."""

from __future__ import annotations
import sys, os, argparse, json, tempfile, subprocess, time, socket, urllib.request
from pathlib import Path
from contextlib import contextmanager
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def server(tmp):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    origin = "http://127.0.0.1:" + str(port)
    with (tmp / "server.log").open("w", encoding="utf8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=log,
            env=dict(os.environ, QC_RUNTIME=str(tmp)),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(
                        (tmp / "server.log").read_text("utf8", errors="replace")[-1800:]
                    )
                try:
                    with urllib.request.urlopen(origin + "/api/wo03/health", timeout=5) as r:
                        assert json.load(r)["equipment_release"] is False
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("local service did not start")
            yield origin
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(20)


def dashboard(page, tmp, offline, live, save):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(10000)

    def click(op, key=None):
        page.locator(f'[data-op="{op}"]' + (f'[data-value="{key}"]' if key else "")).first.click()

    def shot(name):
        if save and not live:
            page.screenshot(path=str(save / (name + ".png")), full_page=True)

    def download(op):
        with page.expect_download() as handle:
            click(op)
        d = handle.value
        f = tmp / d.suggested_filename
        d.save_as(f)
        return f

    def width():
        x = page.evaluate("document.documentElement.scrollWidth - innerWidth")
        assert x <= 1, (page.locator("h1").inner_text(), x)

    page.goto(offline)
    page.locator(".hero").wait_for()
    shot("workbench")
    width()
    if live:
        page.locator("#connection.online").wait_for()
        click("rerun")
        page.locator('[data-op="review"]').wait_for(timeout=320000)
        assert page.locator(".hero").get_attribute("data-level") == "REVIEW"
        assert page.locator(".viz img").count() == 2
        for k, count in [("visual", 3), ("measurement", 1), ("audio", 4)]:
            click("detail", k)
            assert page.locator("dialog img").count() == count
            assert page.locator("dialog img").evaluate_all("(xs)=>xs.every(x=>x.naturalWidth>0)")
            click("close")
        click("review")
        assert page.locator('option[value="CONFIRM_OK"]').count() == 0
        page.fill("[name=reviewer]", "AUTO-TEST")
        page.select_option("[name=action]", "RETEST")
        page.fill("[name=note]", "浏览器临时库验证 <1>，非人工验收")
        page.click("#reviewForm button.primary")
        page.locator("dialog").wait_for(state="hidden")
        click("history")
        assert "AUTO-TEST" in page.locator("dialog").inner_text()
        click("close")
        report = download("report").read_text("utf8")
        assert "AUTO-TEST" in report and "&lt;1&gt;" in report and "data:image" in report
        click("page", "ledger")
        click("filter", "conflict")
        click("event")
        page.locator(".hero").wait_for()
        assert page.locator(".viz img").count() == 2
        from algorithms.vision.fixture import sample

        sample(tmp / "gauge.png")
        click("page", "import")
        click("inputTab", "measurement")
        page.set_input_files("[name=image]", tmp / "gauge.png")
        click("example")
        page.click("#submitTask button.primary")
        page.locator("dialog img").wait_for()
        single = json.loads(download("single").read_text("utf8"))
        assert single["inspection_result"]["status"] == "OK"
        click("close")
        click("inputTab", "inspect")
        page.fill("[name=product_id]", "TEMP-ONLY")
        page.fill("[name=batch_id]", "TEMP-BATCH")
        page.set_input_files("[name=measurement]", tmp / "gauge.png")
        click("example")
        page.click("#submitTask button.primary")
        page.locator(".hero").wait_for(timeout=80000)
        assert page.locator(".hero").get_attribute("data-level") == "REVIEW"
        assert page.locator(".tile .empty").count() == 2
        print(
            "LIVE | 9 stages, original media, review, report, ledger, measurement, partial input OK",
            flush=True,
        )
    for name, expected in [
        ("normal", "OK"),
        ("conflict", "REVIEW"),
        ("oversize", "NG"),
        ("border", "REVIEW"),
        ("reject", "NG"),
        ("missing", "REVIEW"),
    ]:
        click("case", name)
        assert page.locator(".hero").get_attribute("data-level") == expected
        assert page.locator(".flow>div").count() == 9
        assert page.locator(".tile").count() == 3
        click("how")
        assert "pump-review" in page.locator("dialog").inner_text()
        click("close")
        click("audit")
        assert page.locator("dialog details").count() == 9
        page.keyboard.press("Escape")
        for k in ["visual", "measurement"] + (["audio"] if name != "missing" else []):
            click("detail", k)
            page.locator("dialog[open]").wait_for()
            click("close")
        click("source")
        assert "SHA-256" in page.locator("dialog").inner_text()
        click("close")
        f = json.loads(download("json").read_text("utf8"))
        assert (
            "report" not in f
            and not f["images"]
            and f["diagnosis"]["quality_level"] == expected
            and not f["diagnosis"]["production_release"]
        )
        rpt = download("report").read_text("utf8")
        assert (
            "QC03-" + name.upper() in rpt
            and "<style>" in rpt
            and "data:image" not in rpt
            and "模拟配对" in rpt
        )
    print("CASES | 6 verdicts, evidence dialogs, 12 exports OK", flush=True)
    click("page", "metrics")
    assert "FUSION" in json.loads(download("bench").read_text("utf8"))["runs"]
    for k in ["vision", "audio", "fusion", "agent"]:
        click("section", k)
        assert page.locator("table").count() >= 1
        shot("metrics-" + k)
        width()
    click("page", "kb")
    assert page.locator(".kb>.panel").count() == 29
    click("query", "模态冲突")
    page.locator("#busy").wait_for(state="hidden", timeout=60000)
    assert "WO01-TC-06" in page.locator(".kb").inner_text()
    shot("kb")
    click("source")
    click("close")
    page.fill("input[name=q]", "客户正式图纸规定的孔径公差")
    page.locator("#knowledge button.primary").click()
    page.locator("#busy").wait_for(state="hidden")
    assert not page.locator(".kb").count()
    click("clear")
    click("page", "ledger")
    click("list", "bundle")
    click("filter", "review")
    assert page.locator("tbody tr").count() == 4
    click("filter", "conflict")
    assert page.locator("tbody tr").count() == 1
    click("case", "conflict")
    click("page", "import")
    if live:
        click("inputTab", "measurement")
    for value, status in [("20030", "OK"), ("20045", "REVIEW"), ("20070", "NG")]:
        click("preset", value)
        assert page.locator("#trialStatus ." + status).count() == 1
    page.locator("#trialUncertainty").focus()
    page.keyboard.press("End")
    assert page.locator("#trialStatus .REVIEW").count() == 1
    click("preset", "20045")
    shot("trial")
    width()
    for w in (320, 390, 768, 1024, 1440):
        page.set_viewport_size({"width": w, "height": 850})
        for tab in ("desk", "kb", "ledger", "metrics", "import"):
            click("page", tab)
            width()
            if tab == "desk" and w == 390:
                shot("mobile")
            if tab == "metrics":
                for k in ["vision", "audio", "fusion", "agent"]:
                    click("section", k)
                    width()
            if tab == "import" and live:
                for k in ["inspect", "D01", "D02", "D03", "measurement", "audio", "registered"]:
                    click("inputTab", k)
                    width()
    assert not errors, errors
    print("PAGES | metrics, sources, ledger and 5 viewport widths OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=ROOT / "frontend/index.html")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--shots", type=Path)
    ap.add_argument("--url")
    ap.add_argument("--browser", default="msedge")
    args = ap.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        tmp = Path(folder)
        browser = p.chromium.launch(channel=args.browser, headless=True)

        def new():
            return browser.new_page(viewport={"width": 1440, "height": 960}, accept_downloads=True)

        try:
            dashboard(new(), tmp, args.url or args.file.resolve().as_uri(), False, args.shots)
            if args.local:
                with server(tmp) as base:
                    dashboard(new(), tmp, base + "/", True, None)
                    if (ROOT / "web/index.html").exists():
                        with urllib.request.urlopen(base + "/web/index.html") as r:
                            assert r.status == 200
                        with urllib.request.urlopen(base + "/api/health") as r:
                            assert json.load(r)["status"] == "ready"
        finally:
            browser.close()


if __name__ == "__main__":
    main()
