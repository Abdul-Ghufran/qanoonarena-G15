# CPU-only Kaggle kernel: start Arize Phoenix, replay the G15 traces into it, screenshot the UI.
# (Phoenix cannot run on the group laptop: Windows Application Control blocks pandas' DLLs and
#  Docker has no WSL. The traces are the unchanged traces/*.jsonl files.)
import glob, os, shutil, subprocess, sys, time, urllib.request

W = "/kaggle/working"
src = os.path.dirname(glob.glob("/kaggle/input/**/replay_to_phoenix.py", recursive=True)[0])
R = W + "/repo"
os.makedirs(R + "/scripts", exist_ok=True)
os.makedirs(R + "/traces", exist_ok=True)
for f in os.listdir(src):
    dst = R + "/scripts/" + f if f.endswith(".py") else R + "/traces/" + f
    shutil.copy(os.path.join(src, f), dst)
print(os.listdir(R + "/traces"))


def sh(c):
    print("+", c, flush=True)
    return subprocess.run(c, shell=True).returncode


sh("pip install -q arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp-proto-http playwright")
sh("python -m playwright install --with-deps chromium > /dev/null 2>&1")
env = dict(os.environ, PHOENIX_WORKING_DIR=W + "/phoenix_data")
srv = subprocess.Popen("phoenix serve", shell=True, env=env, stdout=open(W + "/phoenix.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        urllib.request.urlopen("http://localhost:6006", timeout=2)
        break
    except Exception:
        time.sleep(3)
os.chdir(R)
for split in ("dev", "test"):
    if glob.glob(f"traces/G15_*_{split}_*.jsonl"):
        sh(f"python scripts/replay_to_phoenix.py --group G15 --split {split} --limit-turns 400")
time.sleep(20)

from playwright.sync_api import sync_playwright  # noqa: E402

shots = W + "/phoenix_screens"
os.makedirs(shots, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 1000})
    pg.goto("http://localhost:6006/projects", wait_until="networkidle")
    time.sleep(5)
    pg.screenshot(path=shots + "/01_projects.png", full_page=True)
    links = pg.locator("a[href*='/projects/']")
    hrefs = []
    for i in range(links.count()):
        h = links.nth(i).get_attribute("href")
        if h and h not in hrefs:
            hrefs.append(h)
    print("projects:", hrefs)
    for k, h in enumerate(hrefs[:8]):
        pg.goto("http://localhost:6006" + h, wait_until="networkidle")
        time.sleep(6)
        pg.screenshot(path=f"{shots}/{k + 2:02d}_project.png", full_page=False)
        rows = pg.locator("table tbody tr")
        if rows.count():
            rows.first.click()
            time.sleep(6)
            pg.screenshot(path=f"{shots}/{k + 2:02d}_trace.png", full_page=False)
    b.close()
srv.terminate()
print(os.listdir(shots))
