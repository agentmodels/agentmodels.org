"""Check what a reader can do in the built book, in headless Chrome.

    uv run --with playwright python3 scripts/check_pages.py http://127.0.0.1:4000

A second argument picks the checks whose name contains it. Each check opens its own page. Exits 1 when one fails.
"""

import asyncio
import pathlib
import sys

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, async_playwright, expect

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = sys.argv[1].rstrip("/")
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
CODE = "(i) => document.querySelectorAll('.CodeMirror')[i].CodeMirror.getValue()"
SET = "([i, code]) => document.querySelectorAll('.CodeMirror')[i].CodeMirror.setValue(code)"
HAS_RESULT = """(i) => {
  const box = document.querySelectorAll('.code-box')[i];
  return box.querySelector('button.run').textContent === 'run' &&
    box.querySelectorAll('.result pre.text, .result svg, .result canvas').length > 0;
}"""


async def open_page(page: Page, path: str) -> None:
    await page.goto(BASE + path)
    if "/chapters/" in path:
        await page.wait_for_selector(".wpedit")


async def boxes_run_by_themselves(page: Page) -> None:
    await open_page(page, "/chapters/2-webppl.html")
    await page.wait_for_function(HAS_RESULT, arg=0)
    last = await page.locator(".code-box").count() - 1
    far = page.locator(".code-box").nth(last)
    assert await far.locator(".result pre.text").count() == 0, "a box far below ran already"
    await far.scroll_into_view_if_needed()
    await page.wait_for_function(HAS_RESULT, arg=last)
    assert await page.locator(".result pre.error").count() == 0


async def exercises_wait(page: Page) -> None:
    await open_page(page, "/chapters/3-agents-as-programs.html")
    box = page.locator(".code-box").last
    assert "???" in await page.evaluate(CODE, await page.locator(".code-box").count() - 1)
    await box.scroll_into_view_if_needed()
    await page.wait_for_timeout(1500)
    assert await box.locator(".result pre").count() == 0, "an exercise ran by itself"


async def readers_run_goes_first(page: Page) -> None:
    # The first box takes seconds; "run" on another one must not wait for it.
    await open_page(page, "/chapters/5d-joint-inference.html")
    slow = page.locator(".code-box").nth(0)
    await slow.scroll_into_view_if_needed()
    await expect(slow.locator("button.run")).to_have_text("running", timeout=15000)
    await page.evaluate(SET, [1, "1 + 41"])
    await page.locator(".code-box button.run").nth(1).click()
    await expect(page.locator(".code-box").nth(1).locator(".result")).to_contain_text(
        "42", timeout=3000
    )
    await expect(slow.locator("button.run")).to_have_text("running")


async def edits_stay_until_reset(page: Page) -> None:
    await open_page(page, "/chapters/2-webppl.html")
    await page.wait_for_function(HAS_RESULT, arg=0)
    book = await page.evaluate(CODE, 0)
    await page.evaluate(SET, [0, "'my version'"])
    await page.reload()
    await page.wait_for_function(HAS_RESULT, arg=0)
    assert await page.evaluate(CODE, 0) == "'my version'"
    box = page.locator(".code-box").first
    await expect(box.locator(".note")).to_have_text("your version")
    await box.get_by_role("button", name="reset").click()
    assert await page.evaluate(CODE, 0) == book
    await expect(box.locator(".note")).to_have_text("")
    await page.reload()
    await page.wait_for_selector(".wpedit")
    assert await page.evaluate(CODE, 0) == book


async def typing_survives_an_update(page: Page) -> None:
    # The editor used to write back the text it had when a box last redrew.
    for path in ("/chapters/2-webppl.html", "/editor.html"):
        await open_page(page, path)
        await page.wait_for_selector(".wpedit .CodeMirror")
        await page.wait_for_timeout(500)
        await page.evaluate("""() => {
          document.querySelector('.drawerButton').click();
          document.querySelector('.CodeMirror').CodeMirror.setValue('typed');
        }""")
        await page.wait_for_timeout(200)
        assert await page.evaluate(CODE, 0) == "typed", f"{path} lost what was typed"


async def links_carry_the_code(page: Page) -> None:
    await page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    await open_page(page, "/chapters/3a-mdp.html")
    code = "// größer\nvar x = [1, 2, 3];\nmap(function(y) { return y * 7; }, x)"
    await page.evaluate(SET, [2, code])
    await page.locator(".code-box").nth(2).get_by_role("button", name="copy link").click()
    await expect(
        page.locator(".code-box").nth(2).get_by_role("button", name="copied")
    ).to_be_visible()
    link = await page.evaluate("navigator.clipboard.readText()")
    await page.evaluate("localStorage.clear()")
    await page.goto("about:blank")
    await page.goto(link)
    await page.wait_for_selector(".wpedit")
    await page.wait_for_timeout(1500)
    assert await page.evaluate(CODE, 2) == code
    box = page.locator(".code-box").nth(2)
    await expect(box).to_be_in_viewport()
    await expect(box.locator(".note")).to_have_text("from a link")
    assert await box.locator(".result pre").count() == 0, "code from a link ran unasked"
    await box.locator("button.run").click()
    await expect(box.locator(".result")).to_contain_text("[7,14,21]")
    # Opening a link must not replace what the reader keeps.
    assert await page.evaluate("Object.keys(localStorage).length") == 0


async def broken_links_show_the_book(page: Page) -> None:
    await open_page(page, "/chapters/3a-mdp.html#box=1.nonsense")
    await page.wait_for_selector(".wpedit")
    await expect(page.locator(".code-box .note").first).to_contain_text("incomplete")
    await page.wait_for_function(HAS_RESULT, arg=0)


async def boxes_open_in_the_editor(page: Page) -> None:
    await open_page(page, "/chapters/3a-mdp.html")
    await page.evaluate(SET, [0, "viz(Infer({model() { return flip(0.3); }}));\n'drawn'"])
    await page.locator(".code-box").first.get_by_role("button", name="open in editor").click()
    await page.wait_for_url("**/editor.html")
    await expect(page.locator("#fileSelector select option:checked")).to_contain_text("box 1")
    assert await page.locator(".wpedit").count() == 1
    await page.locator("button.run").click()
    await expect(page.locator(".result")).to_contain_text("drawn")
    await expect(page.locator(".result svg").first).to_be_visible()


async def editor_keeps_its_example_whole(page: Page) -> None:
    await open_page(page, "/editor.html")
    await page.wait_for_selector(".wpedit")
    await page.wait_for_timeout(800)
    assert await page.locator(".wpedit").count() == 1, "the example is torn into pieces"
    await page.locator("button.run").click()
    await expect(page.locator(".result svg").first).to_be_visible()


async def contents_follow_the_reader(page: Page) -> None:
    await open_page(page, "/chapters/3a-mdp.html")
    contents = page.locator("#contents")
    await expect(contents.locator('[aria-current="page"]')).to_contain_text("3.1")
    await page.wait_for_timeout(600)
    await contents.get_by_role("link", name="Integer Line MDP").click()
    await expect(contents.locator('[aria-current="location"]')).to_have_text("Integer Line MDP")
    await expect(page.locator("#integer-line-mdp")).to_be_in_viewport()


async def contents_open_on_a_phone(page: Page) -> None:
    await page.set_viewport_size({"width": 390, "height": 844})
    await open_page(page, "/chapters/3a-mdp.html")
    contents = page.locator("#contents")
    await expect(contents).not_to_be_visible()
    await page.locator("#contents-toggle").click()
    await expect(contents).to_be_visible()
    await page.keyboard.press("Escape")
    await expect(contents).not_to_be_visible()
    await page.locator("#contents-toggle").click()
    await contents.get_by_role("link", name="Noisy agents").click()
    await expect(contents).not_to_be_visible()


async def first_page_says_things_once(page: Page) -> None:
    await open_page(page, "/")
    title = page.get_by_text("Modeling Agents with Probabilistic Programs", exact=True)
    await expect(title).to_have_count(1)
    assert await page.locator("#contents").count() == 0, "the chapters are listed twice"
    for name in ("Multi-agent models", "Interactive editor"):
        await expect(page.locator("a", has_text=name)).to_have_count(1)
    await page.locator(".toc a", has_text="Multi-agent models").click()
    await expect(page.locator("#contents")).to_be_visible()


async def pages_fit(page: Page) -> None:
    await page.set_viewport_size({"width": 390, "height": 844})
    for path in ["/", "/editor.html", *(f"/chapters/{p.stem}.html" for p in chapters())]:
        await page.goto(BASE + path)
        await page.wait_for_timeout(250)
        wide = await page.evaluate("document.documentElement.scrollWidth")
        assert wide <= 390, f"{path} is {wide} px wide on a phone"


async def text_is_complete(page: Page) -> None:
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    for path in ["/", "/editor.html", *(f"/chapters/{p.stem}.html" for p in chapters())]:
        await page.goto(BASE + path)
        await page.wait_for_load_state("networkidle")
        text = await page.evaluate("document.body.innerText")
        for mark in ("refp:", "reft:", "cite:", "\\(", "\\["):
            assert mark not in text, f"{path} still shows {mark}"
        assert not await page.locator(".katex-error").count(), f"{path} has broken math"
        assert not errors, f"{path}: {errors}"


def chapters() -> list[pathlib.Path]:
    return [
        p for p in sorted((ROOT / "chapters").glob("*.md")) if "stub" not in p.read_text()[:400]
    ]


async def cleared_output_starts_a_new_count(page: Page) -> None:
    # A repeated message adds to the count of the one before. When the output was cleared
    # in between, the editor looked for a line that was gone and the box failed.
    for path in ("/chapters/2-webppl.html", "/editor.html"):
        await open_page(page, path)
        await page.wait_for_selector(".wpedit button.run")
        await page.wait_for_timeout(1500)
        await page.evaluate(
            "window.output = {clear: () => document.querySelector('.wpedit .clearButton').click()}"
        )
        await page.evaluate(SET, [0, "console.warn('same'); output.clear(); console.warn('same'); 'end'"])
        box = page.locator(".wpedit").first
        await box.locator("button.run").click()
        await expect(box.locator(".result pre").last).to_have_text("end")
        assert await box.locator(".result pre.error").count() == 0, f"a box failed on {path}"
        assert "same" in await box.locator(".result").inner_text(), f"{path} lost the message"


async def files_change_address_with_each_build(page: Page) -> None:
    # Cloudflare and browsers keep a file for up to four hours, so a new page must not
    # ask for its scripts and styles at the address the last build used.
    for path in ("/", "/chapters/2-webppl.html", "/editor.html"):
        await page.goto(BASE + path)
        plain = await page.evaluate("""() => [...document.querySelectorAll('script[src], link[rel=stylesheet]')]
          .map(e => e.getAttribute('src') || e.getAttribute('href')).filter(u => !/[?]v=[0-9]+$/.test(u))""")
        assert not plain, f"{path} links files without a version: {plain}"


CHECKS = [
    boxes_run_by_themselves,
    exercises_wait,
    readers_run_goes_first,
    edits_stay_until_reset,
    typing_survives_an_update,
    cleared_output_starts_a_new_count,
    files_change_address_with_each_build,
    links_carry_the_code,
    broken_links_show_the_book,
    boxes_open_in_the_editor,
    editor_keeps_its_example_whole,
    contents_follow_the_reader,
    contents_open_on_a_phone,
    first_page_says_things_once,
    pages_fit,
    text_is_complete,
]


async def run(browser, check, gate) -> bool:
    async with gate:
        context = await browser.new_context(viewport={"width": 1280, "height": 900})
        page = await context.new_page()
        page.set_default_timeout(15000)
        try:
            await check(page)
            print(f"ok    {check.__name__}")
            return True
        # Playwright raises its own Error; expect() and the checks raise AssertionError.
        except (AssertionError, PlaywrightError) as error:
            print(f"FAIL  {check.__name__}: {str(error)[:400]}")
            return False
        finally:
            await context.close()


async def main() -> None:
    chosen = [check for check in CHECKS if ONLY in check.__name__]
    gate = asyncio.Semaphore(4)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        passed = await asyncio.gather(*(run(browser, check, gate) for check in chosen))
        await browser.close()
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    asyncio.run(main())
