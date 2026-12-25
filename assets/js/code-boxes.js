"use strict";

// Code boxes: every <pre> of a chapter becomes a WebPPL editor that
//
// - runs by itself shortly before the reader gets to it, one box at a time;
// - keeps the reader's changes in this browser until they are reset;
// - can be sent as a link, which carries the changed code;
// - can be opened in the interactive editor (/editor.html).
//
// Exercises (code with ??? to fill in) and code from a link wait for "run".

(function () {

  var AHEAD = 700;               // px below the window in which boxes start to run
  var STORE = "agentmodels:box:";
  var IMPORT = "agentmodels:open-in-editor";  // read by editor-page.js

  var boxes = [];
  var queue = [];
  var running = null;            // the box that runs by itself right now


  // Storage can be full or switched off; the book works without it.

  function remember(key, value) {
    try {
      if (value === null) localStorage.removeItem(key);
      else localStorage.setItem(key, value);
      return true;
    } catch (error) {
      return false;
    }
  }

  function recall(key) {
    try { return localStorage.getItem(key); } catch (error) { return null; }
  }

  // The key holds a hash of the book's code: when a chapter changes, an old
  // edit of a different program is not put in its place.
  function storageKey(index, code) {
    var hash = 5381;
    for (var i = 0; i < code.length; i++) hash = (hash * 33 ^ code.charCodeAt(i)) >>> 0;
    return STORE + location.pathname + ":" + index + ":" + hash.toString(36);
  }


  // Links: #box=<number>.<deflated code, base64url>

  function pipe(bytes, stream) {
    return new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer();
  }

  function pack(code) {
    return pipe(new TextEncoder().encode(code), new CompressionStream("deflate-raw"))
      .then(function (buffer) {
        var text = Array.from(new Uint8Array(buffer), function (b) { return String.fromCharCode(b); }).join("");
        return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
      });
  }

  function unpack(packed) {
    var text = atob(packed.replace(/-/g, "+").replace(/_/g, "/"));
    var bytes = Uint8Array.from(text, function (c) { return c.charCodeAt(0); });
    return pipe(bytes, new DecompressionStream("deflate-raw"))
      .then(function (buffer) { return new TextDecoder().decode(buffer); });
  }

  function sharedBox() {
    var match = /^#box=(\d+)(?:\.([\w-]+))?$/.exec(location.hash);
    if (!match) return Promise.resolve(null);
    if (!match[2]) return Promise.resolve({index: +match[1] - 1, code: null});
    return Promise.resolve()
      .then(function () { return unpack(match[2]); })
      .then(function (code) { return {index: +match[1] - 1, code: code}; })
      .catch(function () { return {index: +match[1] - 1, code: null, broken: true}; });
  }


  // One box

  function button(label, title, action) {
    var el = document.createElement("button");
    el.type = "button";
    el.textContent = label;
    el.title = title;
    el.addEventListener("click", action);
    return el;
  }

  function flash(el, label) {
    var before = el.dataset.label || el.textContent;
    el.dataset.label = before;
    // The buttons beside it stay where they are.
    el.style.minWidth = el.offsetWidth + "px";
    el.textContent = label;
    clearTimeout(el.timer);
    el.timer = setTimeout(function () { el.textContent = before; }, 1600);
  }

  function Box(pre, index, shared) {
    var box = this;
    this.index = index;
    this.original = pre.textContent.trim();
    this.key = storageKey(index, this.original);
    this.root = pre.closest(".highlighter-rouge") || pre.parentElement;
    this.root.classList.add("code-box");
    this.root.id = "box-" + (index + 1);
    this.ran = false;

    var isShared = !!shared && shared.index === index && shared.code !== null;
    var kept = recall(this.key);
    var code = isShared ? shared.code : kept !== null ? kept : this.original;
    this.shared = isShared && code !== this.original;
    pre.textContent = code;
    wpEditor.setup(pre, {language: "webppl"});

    this.copyButton = button("copy link", "Copy a link to this box with the code as it is now",
                             function () { box.copyLink(); });
    this.resetButton = button("reset", "Go back to the book's code", function () { box.reset(); });
    this.note = document.createElement("span");
    this.note.className = "note";
    this.tools = document.createElement("div");
    this.tools.className = "box-tools";
    this.tools.append(this.note, this.resetButton, this.copyButton,
      button("open in editor", "Open this code in the interactive editor", function () { box.openInEditor(); }));
    this.root.append(this.tools);
    this.changed(code);
  }

  Box.prototype.ready = function () {
    // The editor mounts itself a frame after setup.
    var frame = this.root.querySelector(".CodeMirror");
    if (!frame) return false;
    if (this.editor) return true;
    var box = this;
    this.editor = frame.CodeMirror;
    this.runButton = this.root.querySelector("button.run");
    this.editor.on("change", function () {
      box.shared = false;
      box.touched = true;
      var code = box.editor.getValue();
      box.changed(code);
      remember(box.key, code === box.original ? null : code);
    });
    this.runButton.addEventListener("click", function (event) {
      // The reader's own run goes first: stop a box that runs by itself.
      if (event.isTrusted) { box.ran = true; if (running && running !== box) running.pause(); }
    });
    // The tools sit in the row of the run button, below code of any length.
    new ResizeObserver(function () {
      box.root.style.setProperty("--tools-top", frame.offsetTop + frame.offsetHeight + "px");
    }).observe(frame);
    return true;
  };

  Box.prototype.changed = function (code) {
    var differs = code !== this.original;
    this.root.classList.toggle("edited", differs);
    this.resetButton.hidden = !differs;
    this.note.textContent = !differs ? "" : this.shared ? "from a link" : "your version";
  };

  Box.prototype.isExercise = function () { return this.original.indexOf("???") !== -1; };

  Box.prototype.busy = function () { return this.runButton.disabled; };

  Box.prototype.run = function () {
    this.ran = true;
    this.runButton.click();
  };

  // Stop a run nobody asked for and let it start again later.
  Box.prototype.pause = function () {
    var cancel = this.root.querySelector("button.cancel");
    if (cancel) cancel.click();
    this.ran = false;
    running = null;
    if (queue.indexOf(this) === -1) queue.push(this);
  };

  Box.prototype.reset = function () {
    this.editor.setValue(this.original);
    if (!this.isExercise() && !this.busy()) this.run();
  };

  Box.prototype.copyLink = function () {
    var box = this;
    var code = this.editor.getValue();
    var base = location.origin + location.pathname + "#box=" + (this.index + 1);
    var link = code === this.original ? Promise.resolve(base)
        : pack(code).then(function (packed) { return base + "." + packed; });
    link.then(function (url) {
      return navigator.clipboard.writeText(url).then(
        function () { flash(box.copyButton, "copied"); },
        function () { window.prompt("Link to this code:", url); });
    });
  };

  Box.prototype.openInEditor = function () {
    var heading = document.querySelector("#main h1");
    var file = {name: heading.textContent.trim() + ", box " + (this.index + 1), code: this.editor.getValue()};
    if (remember(IMPORT, JSON.stringify(file))) location.href = "/editor.html";
  };


  // Boxes near the window run by themselves, in the order of the text. Later
  // boxes may use what earlier ones stored.

  function next() {
    if (running) {
      if (running.busy()) return;
      running = null;
    }
    // Someone else's run (the reader's) goes first.
    if (boxes.some(function (box) { return box.editor && box.busy(); })) return;
    queue = queue.filter(function (box) { return !box.ran && !box.touched; });
    queue.sort(function (a, b) { return a.index - b.index; });
    running = queue.shift() || null;
    if (running) running.run();
  }

  function setupRunning() {
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        var box = boxes[+entry.target.id.slice(4) - 1];
        if (!entry.isIntersecting || document.hidden) return;
        if (box.isExercise() || box.shared || box.ran || queue.indexOf(box) !== -1) return;
        queue.push(box);
      });
    }, {rootMargin: "0px 0px " + AHEAD + "px 0px"});

    var started = false;
    setInterval(function () {
      if (!started) {
        if (!window.webppl || !window.viz || !boxes.every(function (box) { return box.ready(); })) return;
        started = true;
        boxes.forEach(function (box) { seen.observe(box.root); });
      }
      if (!document.hidden) next();
    }, 80);
  }

  sharedBox().then(function (shared) {
    boxes = Array.from(document.querySelectorAll("#main pre:not(#bibtex)"))
      .map(function (pre, index) { return new Box(pre, index, shared); });
    if (!boxes.length) return;
    setupRunning();
    var target = shared && boxes[shared.index];
    if (!target) return;
    if (shared.broken) target.note.textContent = "this link is incomplete, here is the book's code";
    target.root.classList.add("linked");
    // After fonts, math and editors have taken their final height.
    window.addEventListener("load", function () {
      setTimeout(function () { target.root.scrollIntoView({block: "center"}); }, 150);
    });
    if (document.readyState === "complete") target.root.scrollIntoView({block: "center"});
  });
})();
