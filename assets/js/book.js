"use strict";

// The text of the book: citations, math, dates, footnotes and contents.
// Loaded with `defer`, so the page is parsed when this runs. Code boxes are in
// code-boxes.js.

(function () {

  // Citations
  // cite:key, reft:key and refp:key in the text become references from
  // bibliography.bib. doParse (parse-bibtex.js) upper-cases the keys.

  var CITATION = /\b(cite|reft|refp):([\w-]+)/g;

  var ACCENTS = {
    '"u': "ü", '"a': "ä", '"o': "ö", '"U': "Ü", '"A': "Ä", '"O': "Ö",
    "'e": "é", "'a": "á", "'E": "É", "'A": "Á"
  };

  function plainText(tex) {
    return tex
      .replace(/\{?\\(["'])\{?([a-zA-Z])\}?\}?/g, function (whole, accent, letter) {
        return ACCENTS[accent + letter] || whole;
      })
      .replace(/[{}]/g, "");
  }

  function shortAuthors(authors) {
    var names = authors.split(" and ").map(function (name) { return name.split(", ")[0]; });
    if (names.length > 2) return names[0] + " et al.";
    return names.join(" and ");
  }

  function link(href, text, className) {
    var a = document.createElement("a");
    a.href = href;
    a.textContent = plainText(text);
    if (className) a.className = className;
    return a;
  }

  function formatCitation(kind, entry) {
    var url = entry.URL ||
        "https://scholar.google.com/scholar?q=" + encodeURIComponent('"' + entry.TITLE + '"');
    var out = document.createElement("span");
    if (kind === "cite") {
      out.append(entry.URL ? link(url, entry.TITLE) : plainText(entry.TITLE),
                 ". " + plainText(entry.AUTHOR) + " (" + entry.YEAR + ").");
      if (entry.JOURNAL) {
        var journal = document.createElement("em");
        journal.textContent = plainText(entry.JOURNAL);
        out.append(" ", journal, ".");
      }
    } else if (kind === "reft") {
      out.append(link(url, shortAuthors(entry.AUTHOR) + " (" + entry.YEAR + ")", "ref"));
    } else {
      out.append("(", link(url, shortAuthors(entry.AUTHOR) + ", " + entry.YEAR, "ref"), ")");
    }
    out.title = plainText(entry.TITLE);
    return out;
  }

  function textNodesWithCitations() {
    var walker = document.createTreeWalker(document.getElementById("main"), NodeFilter.SHOW_TEXT);
    var found = [];
    while (walker.nextNode()) {
      var node = walker.currentNode;
      CITATION.lastIndex = 0;
      if (CITATION.test(node.data) && !node.parentElement.closest("pre, code")) found.push(node);
    }
    return found;
  }

  function setupCitations() {
    var nodes = textNodesWithCitations();
    if (!nodes.length) return;
    fetch("/bibliography.bib")
      .then(function (response) { return response.text(); })
      .then(function (bibtex) {
        var entries = doParse(bibtex);
        nodes.forEach(function (node) {
          var out = document.createDocumentFragment();
          var end = 0;
          node.data.replace(CITATION, function (whole, kind, key, start) {
            var entry = entries[key.toUpperCase()];
            if (!entry) return whole;
            out.append(node.data.slice(end, start), formatCitation(kind, entry));
            end = start + whole.length;
            return whole;
          });
          out.append(node.data.slice(end));
          node.replaceWith(out);
        });
      });
  }


  // Math
  // kramdown emits \(...\) and \[...\]; KaTeX's auto-render typesets them.

  function setupMath() {
    renderMathInElement(document.getElementById("main"), {
      delimiters: [
        {left: "\\(", right: "\\)", display: false},
        {left: "\\[", right: "\\]", display: true}
      ],
      throwOnError: false
    });
  }


  // Today's date in the citation on the first page

  function setupDates() {
    var today = new Date();
    var date = [today.getFullYear(), today.getMonth() + 1, today.getDate()].join("-");
    document.querySelectorAll(".date").forEach(function (el) { el.textContent = date; });
  }


  // Footnotes open next to their number, on hover, focus or tap.

  function setupFootnotes() {
    var bubble = null, closing;

    function close() {
      if (bubble) bubble.remove();
      bubble = null;
    }

    function closeSoon() { closing = setTimeout(close, 200); }

    function open(event) {
      var mark = event.currentTarget;
      var note = document.getElementById(decodeURIComponent(mark.hash.slice(1)));
      if (!note) return;
      clearTimeout(closing);
      close();
      bubble = document.createElement("aside");
      bubble.className = "footnote-bubble";
      bubble.append.apply(bubble, Array.from(note.cloneNode(true).childNodes));
      bubble.querySelectorAll(".reversefootnote").forEach(function (back) { back.remove(); });
      bubble.addEventListener("mouseenter", function () { clearTimeout(closing); });
      bubble.addEventListener("mouseleave", closeSoon);
      document.body.append(bubble);
      var at = mark.getBoundingClientRect();
      var room = document.documentElement.clientWidth - bubble.offsetWidth - 12;
      bubble.style.left = Math.max(12, Math.min(at.left, room)) + window.scrollX + "px";
      var above = at.bottom + bubble.offsetHeight + 8 > window.innerHeight;
      bubble.style.top = (above ? at.top - bubble.offsetHeight - 8 : at.bottom + 8) + window.scrollY + "px";
    }

    document.querySelectorAll("a.footnote").forEach(function (mark) {
      mark.addEventListener("mouseenter", open);
      mark.addEventListener("focus", open);
      mark.addEventListener("mouseleave", closeSoon);
      mark.addEventListener("blur", closeSoon);
    });
    document.addEventListener("keydown", function (event) { if (event.key === "Escape") close(); });
  }


  // Contents: the sections of this chapter under its title, the current one
  // marked while reading. On narrow screens the contents are a drawer.

  function setupSections() {
    var here = document.querySelector('.contents [aria-current="page"]');
    var headings = Array.from(document.querySelectorAll("#main h2[id], #main h3[id]"))
        .filter(function (heading) { return heading.textContent.trim() !== "Footnotes"; });
    if (!here || !headings.length) return;

    var top = Math.min.apply(null, headings.map(function (h) { return +h.tagName[1]; }));
    var list = document.createElement("ol");
    list.className = "sections";
    var links = headings.map(function (heading) {
      var a = document.createElement("a");
      a.href = "#" + heading.id;
      // Copied after the math is typeset: textContent would repeat every formula.
      a.append.apply(a, Array.from(heading.cloneNode(true).childNodes));
      var item = document.createElement("li");
      if (+heading.tagName[1] > top) item.className = "deeper";
      item.append(a);
      list.append(item);

      var anchor = document.createElement("a");
      anchor.className = "heading-link";
      anchor.href = "#" + heading.id;
      anchor.setAttribute("aria-label", "Link to this section");
      anchor.textContent = "#";
      heading.append(anchor);
      return a;
    });
    here.parentElement.append(list);

    var contents = document.getElementById("contents");
    var current = null, waiting = false;

    function mark() {
      waiting = false;
      var index = -1;
      headings.forEach(function (heading, i) {
        if (heading.getBoundingClientRect().top < 140) index = i;
      });
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) {
        index = headings.length - 1;
      }
      var next = links[index] || null;
      if (next === current) return;
      if (current) current.removeAttribute("aria-current");
      current = next;
      if (!current) return;
      current.setAttribute("aria-current", "location");
      var link = current.getBoundingClientRect(), frame = contents.getBoundingClientRect();
      if (link.top < frame.top + 40 || link.bottom > frame.bottom - 40) {
        contents.scrollTop += link.top - frame.top - frame.height / 3;
      }
    }

    window.addEventListener("scroll", function () {
      if (!waiting) { waiting = true; requestAnimationFrame(mark); }
    }, {passive: true});
    mark();
  }

  function setupDrawer() {
    var button = document.getElementById("contents-toggle");
    var contents = document.getElementById("contents");
    if (!contents) return;  // the first page
    var here = contents.querySelector('[aria-current="page"]');

    function set(open) {
      document.body.classList.toggle("contents-open", open);
      button.setAttribute("aria-expanded", String(open));
      if (open) {
        (contents.querySelector('[aria-current="location"]') || here || contents.querySelector("a")).focus();
      }
    }

    button.hidden = false;
    button.addEventListener("click", function () {
      set(!document.body.classList.contains("contents-open"));
    });
    document.addEventListener("click", function (event) {
      if (!document.body.classList.contains("contents-open")) return;
      if (event.target.closest("#contents-toggle")) return;
      if (event.target.closest("#contents") && !event.target.closest("a")) return;
      set(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && document.body.classList.contains("contents-open")) {
        set(false);
        button.focus();
      }
    });
    if (here) contents.scrollTop = here.offsetTop - 80;
  }

  setupDrawer();
  setupDates();
  setupMath();
  setupSections();
  setupFootnotes();
  setupCitations();
})();
