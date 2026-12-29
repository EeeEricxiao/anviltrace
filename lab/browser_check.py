"""Exercise the built lab offline and over loopback in fresh headless browsers."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import struct
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "anviltrace" / "assets"
CASES = json.loads((ROOT / "study" / "records" / "examples.json").read_bytes())
ASSET_NAMES = {
    "engine.wasm",
    "network.avm",
    "study.avz",
    "peak.avz",
    *(c["id"] + ".avz" for c in CASES),
}
for panel in ("test", "transfer"):
    examples = ROOT / "study" / "records" / panel / "examples.json"
    if examples.exists():
        ASSET_NAMES.update(c["id"] + ".avz" for c in json.loads(examples.read_bytes())["cases"])
FIRST = CASES[0]["id"]
INITIAL = (ASSETS / (FIRST + ".avh")).read_bytes()
MODEL = json.loads((ASSETS / "manifest.json").read_bytes())["sha256"]


@contextmanager
def serve(folder):
    """Expose only the site bundle for the duration of this test."""
    seen = []

    class Site(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            name = "index.html" if path == "/" else path.removeprefix("/")
            if name not in ASSET_NAMES | {"index.html"}:
                self.send_error(404)
                return
            seen.append(name)
            data = (folder / name).read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8" if name == "index.html" else "application/octet-stream",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # deliberately superseded requests

    with ThreadingHTTPServer(("127.0.0.1", 0), Site) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/", seen
        finally:
            server.shutdown()
            thread.join()


def ready(page, **params):
    loc = 'body[data-ready="true"]' + "".join(f'[data-{k}="{v}"]' for k, v in params.items())
    page.wait_for_selector(loc, state="attached")
    expect(page.locator("#error")).to_be_hidden()


def layout(page):
    bad = page.evaluate("""() => {
        const root=document.documentElement;
        const over=Array.from(document.querySelectorAll("button,select,summary,canvas,dialog[open]"))
          .filter(el => {
            const r=el.getBoundingClientRect();
            return r.width>0 && (r.left < -1 || r.right>root.clientWidth+1);
          }).map(el=>el.id||el.outerHTML.slice(0,80));
        if(root.scrollWidth>root.clientWidth+1) over.push('viewport');
        return over;
    }""")
    assert not bad, (page.viewport_size, bad)


def shot(page, folder, name):
    layout(page)
    if folder:
        page.screenshot(path=folder / (name + ".png"), full_page=True, animations="disabled")


def download(page, name):
    page.locator("#save summary").click()
    with page.expect_download() as request:
        page.locator("#" + name).click()
    file = request.value
    assert file.failure() is None
    raw = file.path().read_bytes()
    file.delete()
    return raw


def upload(page, name, data):
    file = {"name": name, "mimeType": "application/octet-stream", "buffer": data}
    page.locator("#user-file").set_input_files(file)


def maps(page):
    x = np.load(io.BytesIO(download(page, "grid")), allow_pickle=False)
    assert x.dtype == np.dtype("<f4") and x.shape == (2, 12, 6, 96, 96)
    assert np.isfinite(x).all() and x.min() >= -2e-6 and x.max() <= 1 + 2e-6
    assert np.diff(x, axis=2).max() <= 2e-6 and np.diff(x[1], axis=0).min() >= -2e-6
    assert (x[0] - x[1]).max() <= 2e-6
    np.testing.assert_allclose(x[0, 0], x[1, 0], atol=2e-6)
    return x


def check_exports(page):
    assert download(page, "historyFile") == INITIAL
    png = download(page, "image")
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", png[16:24]) == (1632, 1034)
    rows = list(csv.DictReader(io.StringIO(download(page, "csv").decode("ascii"))))
    assert len(rows) == 12
    x = maps(page)
    for j, r in enumerate(rows):
        assert r["model_sha256"] == MODEL and r["method"] == "learned"
        assert (r["x"], r["y"], r["level"]) == ("48", "48", "133")
        assert int(r["lead_min"]) == 5 * (j + 1)
        np.testing.assert_allclose([float(r["at"]), float(r["by"])], x[:, j, 2, 48, 48], atol=2e-6)
    assert abs(sum(float(r["first"]) for r in rows) + float(rows[0]["no_hit_60"]) - 1) < 1e-6
    assert [r["observed_hit"] for r in rows[:2]] == ["0", "1"]
    return x


def slider(page, name, value):
    page.locator("#" + name).evaluate(
        """(el,v) => {
        el.value=v;el.dispatchEvent(new Event('input',{bubbles:true}));
    }""",
        str(value),
    )


def series(page):
    return [
        page.locator("#" + name).inner_text()
        for name in (
            "coords",
            "at-value",
            "by-value",
            "run-value",
            "expected",
            "first-detail",
            "actual-value",
        )
    ]


def go_to(page, x, y):
    page.locator("#coords").click()
    page.locator("#cx").fill(str(x))
    page.locator("#cy").fill(str(y))
    page.locator("#cell-form [type=submit]").click()
    expect(page.locator("#coords")).to_have_text(f"{x}, {y}")


def spells(page, folder):
    def wait():
        page.wait_for_selector('#duration[open][data-ready="true"]')

    page.locator("#counts").click()
    wait()
    expect(page.locator("#streak-value")).to_have_text("17.8%")
    expect(page.locator("#duration-hist button")).to_have_count(13)
    expect(page.locator("#duration-observed span.hit").first).to_be_visible()
    shot(page, folder, "duration")
    with page.expect_download() as req:
        page.locator("#duration-csv").click()
    rows = list(csv.DictReader(io.StringIO(req.value.path().read_text(encoding="ascii"))))
    req.value.delete()
    assert len(rows) == 12
    for j, row in enumerate(rows):
        assert row["method"] == "learned" and row["model_sha256"] == MODEL
        assert float(row["p_run_ge"]) <= float(row["p_count_ge"]) + 1e-9
        assert int(row["observed_longest_run"]) <= int(row["observed_count"]) <= j + 1
    page.locator("#duration-length").select_option("1")
    wait()
    expect(page.locator("#streak-value")).to_have_text("44.2%")
    expect(page.locator("#any-value")).to_have_text("44.2%")
    slider(page, "duration-lead", 1)
    page.locator("#duration-length").select_option("6")
    wait()
    expect(page.locator("#streak-value")).to_have_text("0.0%")
    expect(page.locator("#duration-relation")).to_contain_text("fewer")
    page.locator("#streak-map").press("ArrowRight")
    expect(page.locator("#duration-cell")).to_have_text("Cell 49, 48")
    slider(page, "duration-lead", 12)
    page.evaluate("""() => {
        const select=(id,v)=>{
           const el=document.getElementById("duration-"+id);
           el.value=v;el.dispatchEvent(new Event("change",{bubbles:true}));
        };
        for (const length of [1,12,2,5,3]) select("length",length);
        for (const level of [5,0,3,2]) select("level",level);
        for (const method of ["shared","learned","fixed","independent"])select("method",method);
    }""")
    wait()
    ready(page, method="independent")
    expect(page.locator("#duration-length")).to_have_value("3")
    expect(page.locator("#duration-method")).to_have_value("independent")
    expect(page.locator("#duration-level")).to_have_value("2")
    page.locator("#duration-method").select_option("learned")
    wait()
    page.locator("#any-map").press("ArrowLeft")
    expect(page.locator("#streak-value")).to_have_text("17.8%")
    page.locator("#cancel-duration").click()


def interactive(page, folder):
    ready(page, event=FIRST, method="learned", origin=12)
    assert series(page) == [
        "48, 48",
        "29.0%",
        "44.2%",
        "17.8%",
        "1.26 / 12",
        "First hit at +60 min 8.1%",
        "+10 min",
    ], series(page)
    expect(page.locator("#fixed")).to_have_value("68")
    expect(page.locator("body")).not_to_have_attribute("aria-pressed", "true")
    shot(page, folder, "wide")
    snapshot = series(page)
    initial = check_exports(page)
    spells(page, folder)
    assert series(page) == snapshot
    page.locator("#variant-independent").click()
    ready(page, method="independent")
    expect(page.locator("#by-value")).to_have_text("74.9%")
    expect(page.locator("#at-value")).to_have_text("29.0%")
    page.locator("#variant-shared").click()
    ready(page, method="shared")
    expect(page.locator("#by-value")).to_have_text("29.0%")
    altered = maps(page)
    np.testing.assert_array_equal(altered[0], initial[0])
    np.testing.assert_allclose(altered[1], np.maximum.accumulate(initial[0], axis=0), atol=2e-6)
    slider(page, "fixed", 19)
    ready(page, method="fixed")
    expect(page.locator("#rate-label")).to_have_text("19%")
    page.locator("#fitted").click()
    ready(page, method="fixed")
    expect(page.locator("#fixed")).to_have_value("68")
    page.locator("#variant-learned").click()
    ready(page, method="learned")
    assert series(page) == snapshot

    page.locator("#forecast").click(position={"x": 20, "y": 20})
    assert series(page)[0] != "48, 48"
    go_to(page, 0, 0)
    page.locator("#obs").press("ArrowUp")
    page.locator("#obs").press("Shift+ArrowRight")
    expect(page.locator("#coords")).to_have_text("8, 0")
    page.locator("#center").click()
    page.locator("#level").select_option("3")
    page.locator("#run").select_option("1")
    assert series(page)[2] == series(page)[3]
    page.locator("#leads [data-lead='1']").click()
    assert series(page)[1] == series(page)[2]
    page.locator("#level").select_option("2")
    page.locator("#run").select_option("3")
    slider(page, "horizon", 12)
    assert series(page) == snapshot
    page.locator("#inspect").click()
    expect(page.locator("#terms .mix-row")).to_have_count(4)
    expect(page.locator("#detail-result")).to_have_text("29.0%")
    for option in ("at", "actual", "by", "path"):
        page.locator(f"[data-detail={option}]").click()
    slider(page, "detail-lead", 7)
    expect(page.locator("#detail-time")).to_have_text("+35 min")
    page.locator("#detail-canvas").press("ArrowUp")
    expect(page.locator("#detail-cell")).to_have_text("Cell 48, 47")
    shot(page, folder, "trace")
    page.locator("#cancel-detail").click()
    page.locator("#center").click()
    slider(page, "horizon", 12)
    page.locator("#language").click()
    expect(page.locator("html")).to_have_attribute("lang", "zh-CN")
    expect(page.locator("#by-value")).to_have_text("44.2%")
    shot(page, folder, "zh")
    page.locator("#language").click()
    assert series(page) == snapshot

    page.locator("#play").click()
    page.wait_for_selector('body[data-lead="1"],body[data-lead="2"]', state="attached")
    page.keyboard.press("Escape")
    page.locator("#replay").click()
    expect(page.locator("#play-label")).to_have_text("Pause")
    page.locator("#replay").click()
    expect(page.locator("#play-label")).to_have_text("Replay")
    slider(page, "horizon", 12)
    for mode in ("at", "truth", "by"):
        page.locator(f"[data-mode={mode}]").click()
        expect(page.locator("#forecast-unit")).to_have_text("VIL" if mode == "truth" else "P")

    cases = json.loads(page.locator("#config").text_content())["cases"]
    assert len(cases) in (4, 10)
    for j, c in enumerate(cases):
        page.locator("#archive").select_option(str(j))
        ready(page, event=c["id"], origin=c["origin"])
        assert hashlib.sha256(download(page, "historyFile")).hexdigest() == c["history"]
        assert page.locator("#selection-note").is_visible() == (j >= 4)
        for origin in (12, 24, 36):
            if origin == c["origin"]:
                continue
            page.locator("#origin").select_option(str(origin))
            ready(page, event=c["id"], origin=origin)
            assert series(page)[-1] != "Unknown"
    # Force overlapping requests and a new origin before decompression finishes.
    page.evaluate("""() => {
      const change=(id,val)=>{
        const el=document.getElementById(id);
        el.value=val;el.dispatchEvent(new Event("change",{bubbles:true}));
      };
      for(const i of [2,0,3,1,0]) change("archive",i);
      for(const t of [12,36,24,12]) change("origin",t);
    }""")
    ready(page, event=FIRST, origin=12)
    assert series(page) == snapshot
    return initial


def peak_csv(page, source=FIRST, method="context", *, k=2, run=3):
    """Read the file a user receives and check identities independently of the JS rendering."""
    with page.expect_download() as request:
        page.locator("#peak-csv").click()
    file = request.value
    assert file.failure() is None
    assert file.suggested_filename == f"anviltrace-{source}-12-peak-48-48.csv"
    raw = file.path().read_bytes().decode("ascii")
    file.delete()
    rows = list(csv.DictReader(io.StringIO(raw)))
    assert len(rows) == 69 and "personal" not in raw
    fit = hashlib.sha256(
        (ROOT / "study" / "peak" / "records" / "fit.json").read_bytes()
    ).hexdigest()
    level = (16, 74, 133, 160, 181, 219)[k]
    for r in rows:
        assert set(r).isdisjoint({None}) and None not in r.values()
        assert (r["source"], r["model_sha256"], r["fit_sha256"]) == (
            source,
            MODEL,
            fit if method != "demo" else "",
        )
        assert (r["origin"], r["x"], r["y"], int(r["level"]), int(r["run_length"])) == (
            "12",
            "48",
            "48",
            level,
            run,
        )
        assert r["adjustment"] == method
        if r["query"] != "peak":
            assert not r["path_weight"]
        if method != "demo":
            assert not r["manual_log2"]
    data = {}
    for key, n, unit in [
        ("by", 12, "min"),
        ("point", 12, "min"),
        ("first", 12, "min"),
        ("run", 12, "min"),
        ("count", 13, "hits"),
        ("peak", 7, "category"),
        ("expected", 1, ""),
    ]:
        part = [r for r in rows if r["query"] == key]
        assert len(part) == n
        for i, r in enumerate(part):
            assert r["index_unit"] == unit
            assert r["index"] == (str(5 * (i + 1)) if n == 12 else str(i) if n > 1 else "")
        data[key] = np.array([[float(r[c]) for r in part] for c in ("original", "adjusted")])
        assert np.isfinite(data[key]).all()
        if n > 1:
            assert data[key].min() >= -1e-12 and data[key].max() <= 1 + 1e-12
    w = np.array([float(r["path_weight"]) for r in rows if r["query"] == "peak"])
    assert (w > 0).all() and np.isfinite(w).all()
    if method == "demo":
        np.testing.assert_array_equal(w, [1] * 6 + [2 ** float(rows[0]["manual_log2"])])
    q = data["peak"][0] * w
    np.testing.assert_allclose(q / q.sum(), data["peak"][1], rtol=0, atol=2e-12)
    np.testing.assert_allclose(data["peak"].sum(1), 1, rtol=0, atol=2e-12)
    np.testing.assert_allclose(data["count"].sum(1), 1, rtol=0, atol=2e-12)
    np.testing.assert_allclose(data["first"].cumsum(1), data["by"], rtol=0, atol=2e-12)
    np.testing.assert_allclose(
        data["peak"][:, k + 1 :].sum(1), data["by"][:, -1], rtol=0, atol=2e-12
    )
    np.testing.assert_allclose(1 - data["count"][:, 0], data["by"][:, -1], rtol=0, atol=2e-12)
    np.testing.assert_allclose(
        data["count"] @ np.arange(13), data["expected"][:, 0], rtol=0, atol=2e-12
    )
    np.testing.assert_allclose(data["point"].sum(1), data["expected"][:, 0], rtol=0, atol=2e-12)
    assert (data["by"] + 2e-12 >= data["point"]).all()
    assert (data["by"] + 2e-12 >= data["run"]).all()
    assert (np.diff(data["run"], axis=1) >= -2e-12).all()
    assert not data["run"][:, : run - 1].any()
    return data


def peak_layout(page):
    page.wait_for_function("""() => {
        const svg=document.getElementById("pk-plot");
        return svg.clientWidth>0 && svg.viewBox.baseVal.width===svg.clientWidth;
    }""")
    layout(page)
    issue = page.evaluate("""() => {
        const svg=document.querySelector("#pk-plot"), slide=document.querySelector("#pk-lead").getBoundingClientRect();
        const bounds=svg.getBoundingClientRect(), ticks=Array.from(svg.querySelectorAll("text"),el=>el.getBoundingClientRect());
        const visible=el=>!!el.getBoundingClientRect().width && getComputedStyle(el).display!=="none";
        if(!visible(document.querySelector("#pk-map-unit"))||!visible(document.querySelector("#pk-ticks span:nth-child(2)")))return "missing scale";
        if(slide.left<bounds.left-1 || slide.right>bounds.right+1)return "range overflow";
        for (const [i,a] of ticks.entries()){
          if(a.left<bounds.left-1 || a.right>bounds.right+1 || a.height<9)return "small or clipped axis";
          if(ticks.slice(i+1).some(b=>a.left<b.right && a.right>b.left && a.top<b.bottom && a.bottom>b.top))return "tick overlap";
        }
        return null;
    }""")
    assert not issue, (issue, page.viewport_size)


def peak_ui(page, initial, folder):
    page.locator("[data-tab=peak]").click()
    expect(page.locator("#peak-ready")).to_be_visible()
    expect(page.locator("#peak-share")).to_be_hidden()
    expect(page.locator("#pk-start")).to_have_text("44.21%")
    expect(page.locator("#pk-end")).to_have_text("45.01%")
    expect(page.locator("#pk-observation")).to_have_text("First observed hit +10 min")
    expect(page.locator("#pk-hist tbody tr")).to_have_count(7)
    expect(page.locator("#pk-tracks tbody tr")).to_have_count(9)
    expect(page.locator("#pk-tracks .pk-observed .pk-hit").first).to_be_visible()
    baseline = peak_csv(page)
    np.testing.assert_allclose(baseline["point"][0], initial[0, :, 2, 48, 48], rtol=0, atol=2e-6)
    np.testing.assert_allclose(baseline["by"][0], initial[1, :, 2, 48, 48], rtol=0, atol=2e-6)
    peak_layout(page)
    shot(page, folder, "peak")
    canvas = page.locator("#peak-map")
    expect(canvas).to_have_attribute(
        "aria-label", "Change · 48, 48 · +0.794 pp. Click or use arrows to move."
    )
    canvas.press("ArrowUp")
    canvas.press("Shift+ArrowRight")
    expect(page.locator("#pk-coords")).to_have_text("56, 47")
    page.locator("#pk-cell").click()
    page.locator("#cx").fill("0")
    page.locator("#cy").fill("1")
    page.locator("#cell-form [type=submit]").click()
    expect(page.locator("#pk-coords")).to_have_text("0, 1")
    canvas.press("ArrowLeft")
    expect(page.locator("#pk-coords")).to_have_text("0, 1")
    canvas.click(position={"x": 24, "y": 32})
    assert page.locator("#pk-coords").inner_text() != "0, 1"
    page.locator("#pk-largest").click()
    best = page.locator("#pk-coords").inner_text()
    assert best != "48, 48"
    page.locator("#pk-reset").click()
    for field in ("raw", "tilted", "delta"):
        b = page.locator(f"[data-pk-map={field}]")
        b.click()
        expect(b).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#pk-map-unit")).to_have_text("pp" if field == "delta" else "P")
    paths = page.locator("#pk-tracks tbody").inner_html()
    page.locator("#pk-next").click()
    assert paths != page.locator("#pk-tracks tbody").inner_html()
    expect(page.locator("#pk-track-note")).to_contain_text("Draw 2")
    expect(page.locator("#pk-end")).to_have_text("45.01%")
    page.locator("[data-pk-mode=global]").click()
    other = peak_csv(page, method="global")
    assert abs(other["peak"][1, -1] - baseline["peak"][1, -1]) > 1e-4
    page.locator("[data-pk-mode=demo]").click()
    expect(page.locator("#pk-factor")).to_have_text("0.25×")
    manual = peak_csv(page, method="demo")
    expect(page.locator("#pk-end")).to_have_text("40.34%")
    for key in manual:
        np.testing.assert_array_equal(baseline[key][0], manual[key][0])
    slider(page, "pk-weight", 24)
    page.locator("#level").select_option("5")
    up = peak_csv(page, method="demo", k=5)
    a, b = up["by"][:, -1]
    assert abs(b / (1 - b) - 8 * a / (1 - a)) < 1e-11
    page.locator("#pk-neutral").click()
    expect(page.locator("#pk-diff")).to_have_text("0 pp")
    expect(page.locator("#pk-largest")).to_be_disabled()
    unit = peak_csv(page, method="demo", k=5)
    for v in unit.values():
        np.testing.assert_allclose(*v, rtol=0, atol=2e-12)
    page.locator("#level").select_option("2")
    page.locator("[data-pk-mode=context]").click()
    for name in ("point", "first", "run", "count", "by"):
        page.locator("#pk-metric").select_option(name)
        page.locator("#pk-lead").press("Home")
        expect(page.locator("#pk-lead")).to_have_value("0" if name == "count" else "1")
        expect(page.locator("#pk-at")).to_have_text(
            "Exactly 0 hits" if name == "count" else "+5 min"
        )
        page.locator("#pk-lead").press("ArrowRight")
        expect(page.locator("#pk-at")).to_have_text(
            "Exactly 1 hit" if name == "count" else "+10 min"
        )
        page.locator("#pk-lead").press("End")
        expect(page.locator("#pk-lead")).to_have_value("12")
        peak_layout(page)
    page.locator("#pk-plot").click(position={"x": 10, "y": 30})
    expect(page.locator("#pk-at")).to_have_text("+5 min")
    page.locator("#pk-run").select_option("12")
    expect(page.locator("#pk-end")).to_have_text("0%")
    expect(page.locator("#pk-metric")).to_have_value("run")
    longest = peak_csv(page, run=12)
    np.testing.assert_allclose(longest["run"][:, -1], longest["count"][:, -1], rtol=0, atol=2e-12)
    page.locator("#pk-run").select_option("3")
    page.locator("[data-pk-key=count]").click()
    expect(page.locator("#pk-metric")).to_have_value("count")
    page.locator("[data-pk-mode=demo]").click()
    slider(page, "pk-weight", -16)
    for width in (1024, 796, 790, 641, 640, 390, 365, 320, 300):
        page.set_viewport_size({"width": width, "height": 844})
        for lang in ("zh-CN", "en"):
            page.locator("#language").click()
            expect(page.locator("html")).to_have_attribute("lang", lang)
            peak_layout(page)
            if width == 390 and lang == "zh-CN":
                shot(page, folder, "peak-mobile")
    page.set_viewport_size({"width": 1440, "height": 960})
    page.locator("[data-pk-mode=context]").click()
    page.locator("[data-pk-key=by]").click()
    page.locator("#pk-lead").press("End")
    page.locator("[data-tab=lab]").click()
    page.locator("#variant-shared").click()
    ready(page, method="shared")
    page.locator("[data-tab=peak]").click()
    expect(page.locator("#pk-start")).to_have_text("44.21%")
    page.locator("[data-tab=lab]").click()
    page.locator("#variant-learned").click()
    ready(page, method="learned")
    page.locator("[data-tab=peak]").click()
    page.locator("#openFile").click()
    upload(page, "personal.avh", INITIAL)
    ready(page, event="local")
    expect(page.locator("#pk-observation")).to_have_text("Observations unavailable")
    expect(page.locator("#pk-tracks tbody tr")).to_have_count(8)
    replay = peak_csv(page, "local")
    for key in replay:
        np.testing.assert_array_equal(replay[key], baseline[key])
    page.locator("#archive").select_option("0")
    ready(page, event=FIRST)
    page.locator("[data-tab=lab]").click()


def local_data(page, initial):
    page.locator("[data-mode=truth]").click()
    page.locator("#openFile").click()
    with page.expect_download() as request:
        page.locator("#sample-download").click()
    assert request.value.path().read_bytes() == INITIAL
    request.value.delete()
    x = np.frombuffer(INITIAL, dtype=np.uint8).reshape(13, 2, 96, 96)
    invalid = x.copy()
    invalid[0, :, 0, 0] = [2, 3]
    f = io.BytesIO()
    np.save(f, np.asarray(x, dtype=np.int8))
    native = np.random.default_rng(101).integers(0, 255, (13, 384, 384), dtype=np.uint8)
    native[0, :4, :4] = 0
    native[0, 0, 1] = 8
    native_missing = native.copy()
    native_missing[-1, -1, -1] = 255
    broken = io.BytesIO()
    np.save(broken, native_missing)
    for name, bad, msg in [
        ("short.avh", INITIAL[:-1], "Wrong size"),
        ("missing.avh", b"\xff" + INITIAL[1:], "Missing values"),
        ("mean.avh", invalid.tobytes(), "Missing values"),
        ("dtype.npy", f.getvalue(), "Use AVH"),
        ("native-missing.npy", broken.getvalue(), "Missing values"),
    ]:
        upload(page, name, bad)
        expect(page.locator("#file-error")).to_contain_text(msg)
        expect(page.locator("body")).to_have_attribute("data-event", FIRST)
    upload(page, "history.avh", INITIAL)
    ready(page, event="local", method="learned")
    expect(page.locator("#origin")).to_be_disabled()
    expect(page.locator("[data-mode=truth]")).to_be_disabled()
    expect(page.locator("[data-mode=by]")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#actual-value")).to_have_text("Unknown")
    expect(page.locator("#share")).to_have_js_property("hidden", True)
    page.locator("#counts").click()
    page.wait_for_selector('#duration[open][data-ready="true"]')
    expect(page.locator("#duration-facts")).to_contain_text("No future observations")
    expect(page.locator("#duration-observed span.hit")).to_have_count(0)
    page.locator("#cancel-duration").click()
    np.testing.assert_array_equal(maps(page), initial)
    rows = list(csv.DictReader(io.StringIO(download(page, "csv").decode("ascii"))))
    assert all(r["observed_hit"] == "" for r in rows)
    tiles = native.reshape(13, 96, 4, 96, 4)
    pooled = np.stack([tiles.max((2, 4)), np.floor(tiles.mean((2, 4)) + 0.5)], axis=1).astype(
        np.uint8
    )
    assert pooled[0, 1, 0, 0] == 1
    for values, expected in [(x, INITIAL), (native, pooled.tobytes())]:
        for data, version in [(values, (1, 0)), (np.asfortranarray(values), (2, 0))]:
            npy = io.BytesIO()
            np.lib.format.write_array(npy, data, version=version, allow_pickle=False)
            page.locator("#openFile").click()
            upload(page, "local.npy", npy.getvalue())
            expect(page.locator("#open")).to_be_hidden()
            ready(page, event="local")
            assert download(page, "historyFile") == expected
    page.locator("#archive").select_option("0")
    ready(page, event=FIRST)
    expect(page.locator("#actual-value")).to_have_text("+10 min")


def illustrations(page, path, folder):
    cases = json.loads((path / "examples.json").read_bytes())["cases"]
    for i, c in enumerate(cases):
        page.locator(f'[data-rank="{i}"]').click()
        expect(page.locator("#case-name")).to_have_text(c["id"])
        expect(page.locator("#case-rank")).to_contain_text(f"{c['rank']:,} /")
        expect(page.locator("#case-time")).to_have_text(c["issue"].replace("T", " ") + " UTC")
        for j, key in enumerate(["event", "issue_scores", "slice_scores"]):
            full, direct = c[key]
            expect(page.locator("#case-results small").nth(j)).to_contain_text(f"{full:.6f}")
            expect(page.locator("#case-results small").nth(j)).to_contain_text(f"{direct:.6f}")
        if folder and i == 0:
            page.locator("#casebook").screenshot(path=folder / (path.name + "-maps.png"))
        page.locator("#case-map-2").press("ArrowUp")
        page.locator("#case-map-1").press("ArrowLeft")
        expect(page.locator("#case-probe")).to_have_text("x 47 y 47")
        full = np.frombuffer(base64.b64decode(c["maps"][0]), dtype="u1").reshape(96, 96) / 255
        truth = np.frombuffer(base64.b64decode(c["truth"]), dtype="u1").reshape(96, 96) / 255
        expect(page.locator("#case-value-0")).to_have_text(f"{100 * full[47, 47]:.1f}%")
        expect(page.locator("#case-value-2")).to_have_text("Yes" if truth[47, 47] else "No")
        page.locator("#case-open").click()
        ready(page, event=c["id"], origin=c["origin"], method="learned", lead=12)
        expect(page.locator("#selection-note")).to_be_visible()
        expect(page.locator("#selection-note")).to_contain_text(c["id"])
        expect(page.locator("#archive")).to_have_attribute("title", c["id"])
        expect(page.locator("#level")).to_have_value("2")
        expect(page.locator('[data-mode="by"]')).to_have_attribute("aria-pressed", "true")
        rows = list(csv.DictReader(io.StringIO(download(page, "csv").decode("ascii"))))
        assert [(r["x"], r["y"]) for r in rows] == [("47", "47")] * 12
        assert max(int(r["observed_hit"]) for r in rows) == truth[47, 47]
        prediction = maps(page)[1, -1, 2].astype(np.float64)
        np.testing.assert_allclose(prediction, full, atol=0.5 / 255 + 1e-5, rtol=0)
        assert abs(np.square(prediction - truth).mean() - c["slice_scores"][0]) < 2e-6
        page.locator("[data-tab=study]").click()
        expect(page.locator("#case-name")).to_have_text(c["id"])
        layout(page)


def check_calibration(page, panel, method):
    path = ROOT / "study" / "records" / panel / "reliability.csv"
    level = page.locator("#bin-level").input_value()
    lead = page.locator("#bin-lead").input_value()
    kind = page.locator("#outcome").input_value()
    with path.open(encoding="ascii", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (r["task"], r["level"], r["lead"], r["method"]) == (kind, level, lead, method)
        ]
    n = sum(int(r["n"]) for r in rows)
    hits = sum(int(r["hits"]) for r in rows)
    total = sum(float(r["forecast_sum"]) for r in rows)
    gap = sum(abs(float(r["forecast_sum"]) - int(r["hits"])) for r in rows)
    assert n and hits
    expect(page.locator("#bin-counts")).to_contain_text(f"{hits:,} hits in {n:,}")
    expect(page.locator("#bin-mean")).to_have_text(f"{100 * total / n:.3f}%")
    expect(page.locator("#bin-observed")).to_have_text(f"{100 * hits / n:.3f}%")
    expect(page.locator("#bin-ratio")).to_have_text(f"{total / hits:.2f}×")
    expect(page.locator("#bin-gap")).to_have_text(f"{100 * gap / n:.3f} pp")


def study_ui(page, folder):
    page.locator("[data-tab=study]").click()
    expect(page.locator("#evidence")).to_be_visible()
    expect(page.locator("[data-study-link]:visible")).to_have_count(0)
    shot(page, folder, "study")
    page.locator("#language").click()
    shot(page, folder, "study-zh")
    page.locator("#language").click()
    for name in page.locator("#population option").evaluate_all("nodes=>nodes.map(o=>o.value)"):
        page.locator("#population").select_option(name)
        path = ROOT / "study" / "records" / name
        for kind, control in [
            ("point", "calibrated"),
            ("time", "mixture"),
            ("count-rps", "constant-4357"),
            ("run-6", "independent"),
            ("first", "direct-4357"),
            ("first", "calibrated"),
        ]:
            page.locator("#outcome").select_option(kind)
            page.locator("#reference").select_option(control)
            ext = kind in ("count-rps", "run-6")
            source = (path / "duration" if ext else path) / "comparison.csv"
            with source.open(encoding="ascii", newline="") as f:
                r = next(
                    x
                    for x in csv.DictReader(f)
                    if x["gap_hours"] == "8"
                    and x["task"] == kind
                    and x["reference"] == control
                    and x["candidate"] == "main-4357"
                )
            expect(page.locator("#result-loss")).to_have_text(f"{float(r['loss']):.6f}")
            expect(page.locator("#result-baseline")).to_have_text(
                f"{float(r['reference_loss']):.6f}"
            )
            pct = f"{float(r['skill_pct']):+.2f}%".replace("-", "−")
            if abs(float(r["skill_pct"])) >= 0.005:
                expect(page.locator("#result-skill")).to_have_text(pct)
            assert page.locator("#surface").is_visible() == (kind in ("point", "first"))
            assert page.locator("#casebook").is_visible() == (
                name != "validation" and kind == "first"
            )
        if name == "transfer":
            page.locator("#rare-echo").click()
            expect(page.locator("#surface-title")).to_contain_text("219")
            check_calibration(page, name, "main-4357")
            expect(page.locator("#bin-ratio")).to_have_text("2.14×")
            expect(page.locator("#bin-scale")).to_be_checked()
            expect(page.locator("#reliability")).to_contain_text("0.01%")
            if folder:
                page.locator("#calibration").screenshot(path=folder / "rare.png")
            dot = page.locator('#reliability .bin-dot[data-series="1"]').first
            dot.dispatch_event("click")
            expect(page.locator("#bin-rows tbody tr:focus")).to_have_count(1)
            expect(page.locator("#reliability .bin-dot.lit")).to_have_count(1)
            check_calibration(page, name, "calibrated")
            page.locator("#bin-scale").uncheck()
            check_calibration(page, name, "calibrated")
        if name != "validation":
            illustrations(page, path, folder)
        before = page.locator("#result-interval").inner_text()
        page.locator("#group-hours").select_option("16")
        assert page.locator("#result-interval").inner_text() != before
        page.locator("#group-hours").select_option("8")
    page.locator("#population").select_option("validation")
    expect(page.locator("#result-skill")).to_have_text("+16.14%")
    page.locator("#more-methods").click()
    expect(page.locator("#contrast-rows button")).to_have_count(18)
    page.locator('[data-ref="mixture"]').click()
    expect(page.locator("#result-skill")).to_have_text("−1.02%")
    page.locator("#result-reset").click()
    page.locator("#population").select_option("validation")
    expect(page.locator("#surface-grid button")).to_have_count(72)
    page.locator('[data-tile="34"]').click()
    page.locator('[data-tile="34"]').press("ArrowRight")
    expect(page.locator("#surface-gain")).to_have_text("+17.87%")
    before = page.locator("#surface-n").inner_text()
    page.locator("#below").check()
    assert page.locator("#surface-n").inner_text() != before
    with page.expect_download() as req:
        page.locator("#export-surface").click()
    with req.value.path().open(encoding="ascii") as f:
        r = list(csv.DictReader(f))
    req.value.delete()
    assert len(r) == 72 and all(x["subset"] == "below" for x in r)
    assert r[35]["n"] == page.locator("#surface-n").inner_text().replace(",", "")
    page.locator("#bin-level").select_option("181")
    page.locator("#bin-lead").select_option("30")
    page.locator("#bin-legend button").last.click()
    expect(page.locator("#bin-rows caption")).to_contain_text("Calibrated")
    with page.expect_download() as req:
        page.locator("#export-bins").click()
    with req.value.path().open(encoding="ascii") as f:
        bins = list(csv.DictReader(f))
    req.value.delete()
    assert len(bins) == 44 and all(b["level"] == "181" and b["lead_min"] == "30" for b in bins)
    for method in ["main-4357", "calibrated"]:
        assert sum(int(b["n"]) for b in bins if b["method"] == method) == 635 * 3 * 96**2
    page.locator("#reference").select_option("direct-4357")
    expect(page.locator("#bin-lead")).to_have_value("30")
    expect(page.locator("#bin-legend button")).to_have_count(1)
    page.locator("#result-reset").click()
    page.locator("[data-tab=lab]").click()
    expect(page.locator("#lab")).to_be_visible()


def sizes(page, folder):
    for width in (1024, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        for lang in ("en", "zh-CN"):
            if page.locator("html").get_attribute("lang") != lang:
                page.locator("#language").click()
            for section in ("method", "study", "lab"):
                page.locator(f"[data-tab={section}]").click()
                expect(page.locator("#" + section)).to_be_visible()
                if section == "study":
                    expect(page.locator("#evidence")).to_be_visible()
                layout(page)
            page.locator("#inspect").click()
            layout(page)
            page.locator("#cancel-detail").click()
            page.locator("#counts").click()
            page.wait_for_selector('#duration[open][data-ready="true"]')
            layout(page)
            if width == 390 and lang == "zh-CN":
                shot(page, folder, "duration-phone")
            page.locator("#cancel-duration").click()
            if width == 390 and lang == "zh-CN":
                shot(page, folder, "phone")
    page.set_viewport_size({"width": 1440, "height": 960})


def networked(page, url, seen):
    cases = json.loads(page.locator("#config").text_content())["cases"]
    name = "transfer" if len(cases) > 4 else "validation"
    page.goto(url + f"?lang=en&ignored=omit&panel={name}&level=219&lead=60&focus=calibration#study")
    expect(page.locator("#study")).to_be_visible()
    expect(page.locator("#evidence")).to_be_visible()
    expect(page.locator("#population")).to_have_value(name)
    expect(page.locator("#bin-level")).to_have_value("219")
    expect(page.locator("#calibration")).to_be_in_viewport()
    check_calibration(page, name, "main-4357")
    page.locator("#bin-legend button").last.click()
    check_calibration(page, name, "calibrated")
    page.locator("#below").check()
    page.locator("#bin-scale").check()
    page.locator('[data-study-link="calibration"]').click()
    expect(page.locator("#revisit-study")).to_be_visible()
    link = page.locator("#view-link").input_value()
    assert link.startswith(url + "?") and "ignored" not in link and link.endswith("#study")
    assert seen == ["index.html", "study.avz"], seen
    seen.clear()
    page.goto(link)
    expect(page.locator("#calibration")).to_be_in_viewport()
    expect(page.locator("#below")).to_be_checked()
    expect(page.locator("#bin-scale")).to_be_checked()
    check_calibration(page, name, "calibrated")
    page.locator("[data-tab=method]").click()
    expect(page.locator("#method")).to_be_visible()
    assert seen == ["index.html", "study.avz"], seen
    page.locator("[data-tab=lab]").click()
    ready(page, event=FIRST)
    assert set(seen) == {"index.html", "network.avm", "engine.wasm", FIRST + ".avz", "study.avz"}, (
        seen
    )
    page.locator("#origin").select_option("24")
    ready(page, origin=24)
    page.locator("#level").select_option("1")
    page.locator("#run").select_option("4")
    page.locator("[data-mode=at]").click()
    go_to(page, 57, 37)
    slider(page, "fixed", 29)
    ready(page, method="fixed")
    slider(page, "horizon", 7)
    page.locator("#language").click()
    before = series(page)
    page.locator("#save summary").click()
    page.locator("#share").click()
    link = page.locator("#view-link").input_value()
    assert link.startswith(url + "?") and "ignored" not in link
    page.locator("#cancel-revisit").click()
    page.goto(link)
    ready(page, event=FIRST, origin=24, method="fixed", lead=7)
    assert series(page) == before
    expect(page.locator("[data-mode=at]")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#fixed")).to_have_value("29")
    page.goto(url + "?level=219&x=500")
    ready(page, event=FIRST)
    expect(page.locator("#level")).to_have_value("2")
    expect(page.locator("#view-alert")).to_be_visible()
    page.locator("#dismiss-alert").click()
    expect(page.locator("#view-alert")).to_be_hidden()
    seen.clear()
    page.goto(url + "?sample=0&lang=en")
    expect(page.locator("#progress")).to_contain_text("Choose a local")
    page.locator("#openFile").click()
    upload(page, "private.avh", INITIAL)
    ready(page, event="local")
    assert set(seen) == {"index.html", "network.avm", "engine.wasm"}, seen
    expect(page.locator("#share")).to_have_js_property("hidden", True)
    cases = json.loads(page.locator("#config").text_content())["cases"]
    if len(cases) > 4:
        seen.clear()
        page.goto(url + "?lang=en&panel=__proto__&outcome=bad#study")
        expect(page.locator("#study-alert")).to_be_visible()
        expect(page.locator("#population")).to_have_value("test")
        page.locator("#result-reset").click()
        expect(page.locator("#study-alert")).to_be_hidden()
        seen.clear()
        page.goto(url + "?lang=en&panel=test&reference=direct-4357&rank=low&focus=casebook#study")
        expect(page.locator("#casebook")).to_be_in_viewport()
        expect(page.locator("#reference")).to_have_value("direct-4357")
        page.locator("#case-open").click()
        c = cases[4]
        ready(page, event=c["id"], origin=c["origin"], method="learned", lead=12)
        assert sorted(seen) == sorted(
            ["index.html", "study.avz", "network.avm", "engine.wasm", c["id"] + ".avz"]
        ), seen


def peak_web(page, url, seen):
    seen.clear()
    page.goto(url + "?sample=0&lang=en#peak")
    expect(page.locator("#peak-status")).to_contain_text("Choose a local")
    expect(page.locator("#peak-share")).to_be_hidden()
    expect(page.locator("#peak-csv")).to_be_disabled()
    page.locator("#openFile").click()
    upload(page, "personal.avh", INITIAL)
    ready(page, event="local")
    expect(page.locator("#peak-share")).to_be_hidden()
    peak_csv(page, source="local")
    assert sorted(seen) == sorted(["index.html", "engine.wasm", "network.avm"]), seen
    seen.clear()
    page.goto(
        url
        + "?lang=zh&ignored=omit&event=1&level=219&origin=24&x=40&y=27&lead=20&run=2&tilt=demo&power=8&field=tilted&metric=count&draw=65535&count=7#peak"
    )
    ready(page, event=CASES[1]["id"], origin=24)
    expect(page.locator("#pk-coords")).to_have_text("40, 27")
    expect(page.locator("#pk-weight")).to_have_value("8")
    expect(page.locator("#pk-factor")).to_have_text("2×")
    expect(page.locator("#pk-at")).to_have_text("恰好 7 帧")
    expect(page.locator("#pk-track-note")).to_contain_text("65536")
    page.locator("#pk-next").click()
    expect(page.locator("#pk-track-note")).to_contain_text("抽样组 1 ")
    page.locator("#peak-map").press("ArrowDown")
    page.locator("[data-pk-map=raw]").click()
    page.locator("#pk-lead").press("ArrowLeft")
    page.locator("#pk-next").click()
    snapshot = page.locator("#pk-tracks tbody").inner_html()
    adjusted = page.locator("#pk-end").inner_text()
    page.locator("#peak-share").click()
    expect(page.locator("#revisit-peak")).to_be_visible()
    link = page.locator("#view-link").input_value()
    assert link.startswith(url + "?") and link.endswith("#peak") and "ignored" not in link
    assert sorted(seen) == sorted(
        ["index.html", "engine.wasm", "network.avm", CASES[1]["id"] + ".avz"]
    ), seen
    seen.clear()
    page.goto(link)
    ready(page, event=CASES[1]["id"], origin=24)
    expect(page.locator("#pk-coords")).to_have_text("40, 28")
    expect(page.locator("#pk-run")).to_have_value("2")
    expect(page.locator("#pk-at")).to_have_text("恰好 6 帧")
    expect(page.locator("#pk-factor")).to_have_text("2×")
    expect(page.locator("[data-pk-map=raw]")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#pk-end")).to_have_text(adjusted)
    assert page.locator("#pk-tracks tbody").inner_html() == snapshot
    page.locator("#openFile").click()
    upload(page, "personal.avh", INITIAL)
    ready(page, event="local")
    expect(page.locator("#peak-share")).to_be_hidden()
    expect(page.locator("#pk-observation")).to_have_text("暂无后续实测")
    assert sorted(seen) == sorted(
        ["index.html", "engine.wasm", "network.avm", CASES[1]["id"] + ".avz"]
    ), seen
    page.goto(url + "?lang=en&tilt=demo&power=25&power=0&metric=oops#peak")
    ready(page, event=FIRST)
    expect(page.locator("#view-alert")).to_be_visible()
    expect(page.locator("[data-pk-mode=context]")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#pk-metric")).to_have_value("by")
    expect(page.locator("#pk-end")).to_have_text("45.01%")


def peak_evidence(page, folder):
    page.locator("#ps-ready").wait_for()
    expect(page.locator("#issue-tools")).to_be_hidden()
    expect(page.locator("#ps-share")).to_be_hidden()
    expect(page.locator("#ps-result")).to_have_text("+0.586%")
    expect(page.locator("#ps-meta")).to_have_text("Primary comparison")
    expect(page.locator("#ps-ci")).to_contain_text("+0.422% to +0.736%")
    expect(page.locator("#ps-rows .better")).to_have_count(1)
    expect(page.locator("#ps-rows .worse")).to_have_count(1)
    expect(page.locator("#ps-rows .uncertain")).to_have_count(1)
    expect(page.locator("#ps-values")).to_contain_text("778 / 0 / 375")
    expect(page.locator("#ps-table")).to_contain_text("3.241×")
    expect(page.locator("#ps-rare")).to_contain_text("226 clips")
    expect(page.locator("#ps-bars button")).to_have_count(6)
    expect(page.locator("#ps-parts-note")).to_contain_text("Total +0.586%")
    expect(page.locator("#ps-level-note")).to_contain_text("10,671 / 31,878,144")
    shot(page, folder, "peak-results")
    page.locator('#ps-bars button[data-level="74"]').press("Enter")
    expect(page.locator("#ps-rare")).to_contain_text(
        "VIL ≥ 74 occurred in 1,088 clips across 63 of 63 blocks"
    )
    expect(page.locator("#ps-target")).to_have_value("74")
    expect(page.locator("#ps-score")).to_have_value("level")
    expect(page.locator("#ps-outcome")).to_contain_text("VIL ≥ 74")
    expect(page.locator("#ps-meta")).to_have_text("Exploratory comparison")
    page.locator("#ps-all-levels").click()
    expect(page.locator("#ps-meta")).to_have_text("Primary comparison")
    expect(page.locator("#ps-result")).to_have_text("+0.586%")
    page.locator("#ps-score").select_option("point")
    expect(page.locator("#ps-parts")).to_be_hidden()
    page.locator("#ps-pair").select_option("global-vs-raw")
    expect(page.locator("#ps-table tr.active")).to_contain_text("Global fit")
    page.locator("#ps-reset").click()
    page.locator("#ps-gap").select_option("16")
    expect(page.locator("#ps-meta")).to_have_text("Exploratory comparison")
    expect(page.locator("#ps-ci")).to_contain_text("+0.416% to +0.745%")
    expect(page.locator("#ps-rare")).to_contain_text("226 clips across 43 of 49 blocks")
    page.locator("#ps-reset").click()
    page.locator("[data-period=may-aug]").click()
    expect(page.locator("#ps-result")).to_have_text("−0.214%")
    expect(page.locator("#ps-table")).to_contain_text("0.620×")
    expect(page.locator('#ps-bars button[data-level="219"] strong')).to_contain_text("−0.1537")
    page.locator("#ps-score").select_option("level")
    expect(page.locator("#ps-result")).to_have_text("−6.968%")
    expect(page.locator("#ps-reduction")).to_contain_text("Single-level reduction −6.968%")
    page.locator("[data-period=sep]").press("Enter")
    expect(page.locator("#ps-result")).to_have_text("−8.164%")
    expect(page.locator("#ps-rare")).to_contain_text("zero probability")
    page.locator(".ps-calibration summary").click()
    page.locator("#ps-target").select_option("74")
    page.locator("#ps-method").select_option("raw")
    page.locator("#ps-pair").select_option("context-vs-global")
    page.locator("#ps-score").select_option("peak")
    expect(page.locator("#ps-result")).to_have_text("+0.473%")
    expect(page.locator("#ps-bins-note")).to_contain_text("VIL ≥ 74")
    expect(page.locator("#ps-rare")).to_contain_text("289 clips across 15 of 15 blocks")
    assert page.locator("#ps-bins tbody tr").count() > 10
    for button, count in (("ps-export", 180), ("ps-bins-csv", 486)):
        with page.expect_download() as request:
            page.locator("#" + button).click()
        file = request.value
        assert not file.failure()
        rows = list(csv.DictReader(io.StringIO(file.path().read_bytes().decode("ascii"))))
        file.delete()
        assert len(rows) == count
        if button == "ps-export":
            primary = [r for r in rows if r["primary"] == "1"]
            assert len(primary) == 1 and primary[0]["period"] == "jan-apr"
            assert abs(float(primary[0]["skill_pct"]) - 0.5860582198685402) < 1e-10
            parts = [
                float(r["peak_contribution_pp"])
                for r in rows
                if r["period"] == "jan-apr"
                and r["pair"] == "context-vs-raw"
                and r["hours"] == "8"
                and r["peak_contribution_pp"]
            ]
            assert len(parts) == 6 and abs(sum(parts) - float(primary[0]["skill_pct"])) < 1e-12
        else:
            assert all(r["period"] == "sep" for r in rows)
            assert sum(int(r["cells"]) for r in rows) == 8183808 * 18
    for w in (1366, 962, 820, 641, 620, 390, 320, 300):
        page.set_viewport_size({"width": w, "height": 844})
        for lang in ("zh-CN", "en"):
            page.locator("#language").click()
            expect(page.locator("html")).to_have_attribute("lang", lang)
            layout(page)
            assert (
                page.evaluate("""() => Array.from(document.querySelectorAll(
              "#ps-ready :is(table,button,dd,div)")).every(el=>el.scrollWidth<=el.clientWidth+2)""")
            ), (lang, w)
            if w == 390 and lang == "zh-CN":
                shot(page, folder, "peak-results-mobile")
    page.set_viewport_size({"width": 1440, "height": 960})
    page.locator("#ps-reset").click()
    expect(page.locator("#ps-target")).to_have_value("219")
    expect(page.locator("#ps-result")).to_have_text("+0.586%")
    expect(page.locator("#ps-method")).to_be_hidden()


def peak_evidence_link(page, url, seen):
    seen.clear()
    page.goto(
        url
        + "?lang=zh&event=omit&score=level&period=may-aug&gap=16&target=181&pair=context-vs-global&bin=raw&expanded=1#peak-study"
    )
    expect(page.locator("#ps-ready")).to_be_visible()
    expect(page.locator("#ps-method")).to_have_value("raw")
    expect(page.locator("#ps-level-title")).to_contain_text("5 至 8 月")
    expect(page.locator("#ps-bins-note")).to_contain_text("VIL ≥ 181")
    expect(page.locator("#ps-score")).to_have_value("level")
    expect(page.locator("#ps-gap")).to_have_value("16")
    page.locator("#ps-target").select_option("219")
    page.locator("#ps-pair").select_option("context-vs-raw")
    page.locator("#ps-gap").select_option("8")
    expect(page.locator("#ps-result")).to_have_text("−6.968%")
    expect(page.locator("#ps-reduction")).to_contain_text("本阈值误差相对降幅 −6.968%")
    page.locator("#ps-share").click()
    link = page.locator("#view-link").input_value()
    assert link.startswith(url + "?") and link.endswith("#peak-study") and "omit" not in link
    assert seen == ["index.html", "peak.avz"], seen
    seen.clear()
    page.goto(link)
    expect(page.locator("#ps-result")).to_have_text("−6.968%")
    expect(page.locator("#ps-reduction")).to_contain_text("本阈值误差相对降幅 −6.968%")
    expect(page.locator("#ps-method")).to_be_visible()
    expect(page.locator("#ps-method")).to_have_value("raw")
    assert seen == ["index.html", "peak.avz"], seen
    seen.clear()
    page.goto(url + "?lang=en&pair=__proto__&score=first&target=16&target=219#peak-study")
    expect(page.locator("#ps-invalid")).to_be_visible()
    expect(page.locator("#ps-result")).to_have_text("+0.586%")
    page.locator("#ps-reset").click()
    expect(page.locator("#ps-invalid")).to_be_hidden()
    page.locator(".ps-head a").click()
    ready(page, event=FIRST)
    expect(page.locator("#peak-ready")).to_be_visible()
    page.locator("#peak a[href='#peak-study']").click()
    expect(page.locator("#ps-ready")).to_be_visible()
    assert sorted(seen) == sorted(
        ["index.html", "peak.avz", "network.avm", "engine.wasm", FIRST + ".avz"]
    ), seen


def damaged(page, url, site):
    for name, message in [
        ("study.avz", "Unable to verify"),
        ("peak.avz", "Could not verify"),
        (FIRST + ".avz", "verify the clip"),
        ("network.avm", "Local inference failed"),
    ]:
        if name == "peak.avz" and not (site / name).exists():
            continue
        raw = (site / name).read_bytes()
        corrupt = bytes([raw[0] ^ 1]) + raw[1:]

        attempts = []

        def replace(route, *, payload=corrupt, seen=attempts):
            seen.append(route.request.url)
            route.fulfill(status=200, body=payload, content_type="application/octet-stream")

        page.route(url + name, replace, times=1)
        if name == "peak.avz":
            page.goto(url + "?lang=en&check=peak#peak-study")
            expect(page.locator("#ps-message")).to_contain_text(message)
            expect(page.locator("#ps-ready")).to_be_hidden()
            page.locator("#ps-retry").click()
            expect(page.locator("#ps-ready")).to_be_visible()
            assert attempts == [url + name]
            continue
        if name == "study.avz":
            # A hash-only transition retains the already verified table in memory.
            # Force a fresh document to exercise a corrupt initial response.
            page.goto(url + "?lang=en&check=study#study")
            expect(page.locator("#study-message")).to_contain_text(message)
            expect(page.locator("#evidence")).to_be_hidden()
            page.locator("#study-retry").click()
            expect(page.locator("#evidence")).to_be_visible()
            assert attempts == [url + name]
            continue
        page.goto(url + "?lang=en&check=" + name + "#peak")
        expect(page.locator("#reason")).to_contain_text(message)
        assert attempts == [url + name]
        expect(page.locator("#grid")).to_be_disabled()
        expect(page.locator("#peak-csv")).to_be_disabled()
        expect(page.locator("#peak-ready")).to_be_hidden()
        page.locator("#retry").click()
        ready(page, event=FIRST)
        expect(page.locator("#pk-end")).to_have_text("45.01%")


def run(p, engine, build, folder):
    chrome = engine == "chrome"
    launch = getattr(p, "chromium" if chrome else engine).launch
    options = (
        {"channel": "chrome", "args": ["--disable-background-networking", "--disable-gpu"]}
        if chrome
        else {}
    )
    with serve(build / "site") as (url, seen):
        browser = launch(headless=True, **options)
        print(engine, browser.version, flush=True)
        try:
            context = browser.new_context(
                locale="en-US", viewport={"width": 1440, "height": 960}, service_workers="block"
            )
            errors = []

            def restrict(route):
                target = route.request.url
                if target.startswith(url) or urlsplit(target).scheme in {"file", "data", "blob"}:
                    route.continue_()
                else:
                    errors.append("External request to " + target)
                    route.abort()

            context.route("**/*", restrict)
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.set_default_timeout(15000)
            if folder:
                folder = folder / engine
                folder.mkdir(exist_ok=True, parents=True)
            page.goto((build / "AnvilTrace.html").resolve().as_uri())
            initial = interactive(page, folder)
            peak_ui(page, initial, folder)
            local_data(page, initial)
            study_ui(page, folder)
            sizes(page, folder)
            if page.evaluate(
                "JSON.parse(document.getElementById('config').textContent).peakStudyBytes"
            ):
                page.goto((build / "AnvilTrace.html").resolve().as_uri() + "?lang=en#peak-study")
                peak_evidence(page, folder)
            assert not seen, seen
            assert not errors, errors
            print("Offline inference, exports, uploads and mobile checks passed", flush=True)
            networked(page, url, seen)
            peak_web(page, url, seen)
            if page.evaluate(
                "JSON.parse(document.getElementById('config').textContent).peakStudyBytes"
            ):
                peak_evidence_link(page, url, seen)
            damaged(page, url, build / "site")
            assert not errors, errors
            print(
                "Lazy loading, replay URL, manual mode, digest checks and retry passed", flush=True
            )
        finally:
            browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument(
        "--engine",
        nargs="+",
        choices=["chrome", "chromium", "firefox", "webkit"],
        default=["chromium"],
    )
    p.add_argument("--screens", type=Path)
    args = p.parse_args()
    with sync_playwright() as playwright:
        for engine in args.engine:
            run(playwright, engine, args.build, args.screens)


if __name__ == "__main__":
    main()
