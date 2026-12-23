"""Run every code box of the built book in headless Chrome and report what fails.

    uv run --with playwright python3 scripts/check_codeboxes.py http://127.0.0.1:4000

Options: --only SUBSTRING (chapters whose path contains it), --json FILE (all results),
--limit SECONDS (longest a box may run, default 25), --jobs N (chapters at once, default 5).
Exercises (code with ??? to fill in) are skipped. Exits 1 when a box fails.
"""

import argparse
import asyncio
import json
import pathlib
import sys

from playwright.async_api import async_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent

RUN_BOX = """async ([index, limit]) => {
  const box = document.querySelectorAll('.wpedit')[index];
  box.scrollIntoView();
  if (box.querySelector('.CodeMirror').CodeMirror.getValue().includes('???')) return null;
  const button = box.querySelector('button.run');
  // The page runs boxes by itself: let that end first.
  while (button.disabled) await new Promise(r => setTimeout(r, 50));
  const start = performance.now();
  button.click();
  await new Promise(r => setTimeout(r, 60));
  while (button.textContent !== 'run' && performance.now() - start < limit * 1000)
    await new Promise(r => setTimeout(r, 50));
  const finished = button.textContent === 'run';
  const seconds = (performance.now() - start) / 1000;
  await new Promise(r => setTimeout(r, 50));
  const error = box.querySelector('.result pre.error');
  return {
    index, finished, seconds: Math.round(seconds * 100) / 100,
    error: error ? error.textContent.slice(0, 200) : null,
    output: box.querySelector('.result').textContent.length,
    drawings: box.querySelectorAll('.result svg, .result canvas').length,
  };
}"""


async def check_chapter(browser, base, chapter, limit, gate):
    async with gate:
        context = await browser.new_context(viewport={"width": 1280, "height": 900})
        page = await context.new_page()
        await page.goto(f"{base}/chapters/{chapter}.html", timeout=60000)
        await page.wait_for_timeout(500)
        count = await page.locator(".wpedit").count()
        results = []
        for index in range(count):
            result = await page.evaluate(RUN_BOX, [index, limit])
            if result is None:
                continue
            results.append({"chapter": chapter, **result})
            if not result["finished"]:
                # A box that is still running blocks the queue: start afresh for the next one.
                await page.reload()
                await page.wait_for_timeout(500)
        await context.close()
        return results


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--only", default="")
    parser.add_argument("--json")
    parser.add_argument("--limit", type=float, default=25)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    chapters = [
        path.stem
        for path in sorted((ROOT / "chapters").glob("*.md"))
        if args.only in path.stem and "~~~~" in path.read_text()
    ]
    gate = asyncio.Semaphore(args.jobs)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        runs = await asyncio.gather(
            *(check_chapter(browser, args.base, c, args.limit, gate) for c in chapters)
        )
        await browser.close()
    results = [result for run in runs for result in run]
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=1))
    failed = [r for r in results if r["error"] or not r["finished"]]
    for r in failed:
        print(
            f"{r['chapter']} box {r['index'] + 1}: {r['error'] or 'still running after ' + str(r['seconds']) + ' s'}"
        )
    print(f"{len(results) - len(failed)} of {len(results)} boxes ran cleanly")
    sys.exit(1 if failed or not results else 0)


asyncio.run(main())
