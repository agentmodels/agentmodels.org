# Modeling Agents with Probabilistic Programs

Source for [agentmodels.org](https://agentmodels.org), an interactive online book on modeling rational and biased agents for (PO)MDPs and reinforcement learning using probabilistic programs. Code examples run directly in the browser via [WebPPL](http://webppl.org).

By Owain Evans, Andreas Stuhlmüller, John Salvatier, and Daniel Filan.

## Local development

With Docker (no Ruby setup needed):

~~~~
docker compose up
~~~~

Or with a local Ruby (3.x):

~~~~
bundle install
bundle exec jekyll serve
~~~~

Either way, the site is served at <http://localhost:4000>.

Before pushing, run `scripts/check`: it builds the site, checks its links, runs every code box of the book and tries what a reader can do (kept edits, links, contents, the editor), in about a minute. It needs [uv](https://docs.astral.sh/uv/) and Chrome.

## How the site works

- **Chapters** live in `chapters/*.md` (Jekyll/kramdown Markdown). The front matter sets title and description, the file name sets the order. Chapters with `is_section: true` count 1, 2, 3, the others 3.1, 3.2, as the text refers to them. `hidden: true` and `status: stub` keep a page out of the contents.
- **Contents** (`_includes/contents.html`) stay beside the text; on narrow screens they are a drawer. The first page (`index.md`) has neither them nor the header: it has its own title, authors (`_includes/authors.html`) and list of chapters. `assets/js/book.js` adds the sections of the open chapter and marks the one being read.
- **Code boxes** (`assets/js/code-boxes.js`): every `~~~~` fenced block becomes an editable WebPPL editor.
    - Boxes run by themselves, one at a time, shortly before they scroll into view. Code containing `???` is an exercise and waits for "run".
    - A reader's changes stay in their browser until "reset". When the book's code of a box changes, old edits of it are ignored.
    - "copy link" makes a link that carries the changed code. Code from a link never runs unasked.
    - "open in editor" puts the code into a file of the interactive editor (`editor.md`, `assets/js/editor-page.js`).
- **Math** is written as kramdown `$$...$$` and rendered by KaTeX in the browser.
- **Citations**: `refp:key`, `reft:key` and `cite:key` in the text are resolved in the browser against `bibliography.bib`.
- **Scripts** are deferred, so the text shows before the 1.3 MB (compressed) of editor, drawings and WebPPL arrive. Their order in `_includes/head.html` matters.
- **Vendored assets**: all third-party JS, CSS and fonts (KaTeX, Merriweather, the WebPPL editor and viz bundles) are checked in under `assets/vendor/`. The site has no runtime dependencies on external CDNs.

## The WebPPL bundle (intentionally frozen)

`assets/js/webppl.min.js` is a 2019 build of WebPPL bundled with the packages the book uses (`webppl-agents`, `webppl-dp`, `webppl-timeit`, `webppl-nn`). WebPPL is no longer actively maintained, so the bundle is **frozen on purpose**: the goal is keeping the book's examples working, not tracking upstream.

If you ever need to regenerate it, the historical recipe is in `scripts/update-webppl` (uses the dependencies pinned in `package.json`); expect to need an old Node version.

## Local patches to the vendored bundles

Each is marked `PATCHED (agentmodels.org)`. Keep them if you ever replace or rebuild the bundles.

In `assets/vendor/webppl-editor-1.0.5.js`, the upstream webppl-editor 1.0.5 build:

1. **Trampoline resumption** ([#41](https://github.com/agentmodels/agentmodels.org/issues/41)). The editor used to set `global.resumeTrampoline = prepared.runner`. The bundled WebPPL sets `resumeTrampoline` itself inside `prepare()` and no longer returns `prepared.runner`, so that line overwrote it with `undefined` and code boxes that call `viz()` never finished. The editor assigns it only when `prepared.runner` exists.
2. **Mounting in hidden tabs**. Editors mount inside a `requestAnimationFrame` callback, and browsers don't fire those in background tabs, so a chapter opened in a background tab (or prerendered, or loaded by headless Chrome) kept its plain `<pre>` blocks. When `document.hidden` is true the editor mounts with `setTimeout` instead.

3. **Typing while a box redraws**. The bundled react-codemirror wrote the text it had at the last redraw back into the editor, so keys pressed since then were lost. The editor's own text is never overwritten.

4. **Repeated messages after the output was cleared**. The editor counts a message that repeats the one before it. When the output had been cleared in between (its X, or running the box again), it looked for a line that was gone, and the box failed. It shows the message as a new line instead.

In `assets/vendor/webppl-homepage.js`, the interactive editor (it bundles its own copies of the editor and of viz, so `editor.html` loads neither of the others), has patches 3 and 4 too, and:

5. **Code from a chapter**. It calls `window.addSentFile` after setting up its files, which takes in what "open in editor" sent.

6. **Button names**. Its buttons say "markdown", "maximize" and "restore" instead of ".md" and arrows, and the block buttons have titles. The button under a code box that shows the WebPPL version and seed has a title in both bundles.

## Deployment

The site is published with GitHub Pages from the `gh-pages` branch — pushing to `gh-pages` deploys. The `Gemfile` pins the [`github-pages`](https://pages.github.com/versions/) gem so local builds match production. CI (GitHub Actions) builds the site and checks internal links on every push.

Cloudflare serves the site and keeps files for up to four hours, so every script and stylesheet is linked with the build time in its address (`_includes/head.html`). Don't request a new file's address before the build is live: Cloudflare keeps the "not found" for ten minutes.

## Repo layout

~~~~
chapters/        Book chapters (Markdown)
index.md         Landing page and table of contents
editor.md        Interactive WebPPL editor page
bibliography.bib Citations, rendered client-side
assets/css       Site stylesheet
assets/js        book.js (text), code-boxes.js, editor-page.js, frozen WebPPL bundle
assets/vendor    Vendored third-party assets
assets/img       Figures
assets/tex       LaTeX sources for some figures
_layouts, _includes  Jekyll templates
notes/, scratch/ Old planning notes (not published)
scripts/         check (the gate, with check_pages.py and check_codeboxes.py) and the
                 WebPPL bundle rebuild scripts, none used by the site build
docker-compose.yml  Local Jekyll server (docker compose up)
~~~~
