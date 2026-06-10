/* ============================================================
   toolproxy docs — vanilla JS
   - syntax highlighting (highlight.js)
   - copy buttons on code blocks
   - TOC active-section highlighting on scroll
   - mobile nav toggle
   ============================================================ */
(function () {
  "use strict";

  /* ---- 1. Syntax highlighting ---- */
  if (window.hljs) {
    document.querySelectorAll("pre code").forEach(function (block) {
      // skip the plain ASCII diagram
      if (!block.closest("pre").classList.contains("diagram")) {
        window.hljs.highlightElement(block);
      }
    });
  }

  /* ---- 2. Copy buttons ---- */
  document.querySelectorAll("pre").forEach(function (pre) {
    if (pre.classList.contains("diagram")) return;
    var code = pre.querySelector("code");
    if (!code) return;

    var btn = document.createElement("button");
    btn.className = "copy-btn";
    btn.type = "button";
    btn.textContent = "Copy";
    btn.setAttribute("aria-label", "Copy code to clipboard");

    btn.addEventListener("click", function () {
      var text = code.innerText;
      var done = function () {
        btn.textContent = "Copied!";
        btn.classList.add("copied");
        setTimeout(function () {
          btn.textContent = "Copy";
          btn.classList.remove("copied");
        }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallbackCopy);
      } else {
        fallbackCopy();
      }
      function fallbackCopy() {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); done(); } catch (e) { /* noop */ }
        document.body.removeChild(ta);
      }
    });

    pre.appendChild(btn);
  });

  /* ---- 3. TOC active-section highlighting ---- */
  var tocLinks = Array.prototype.slice.call(
    document.querySelectorAll(".toc a")
  );
  var idToLink = {};
  var targets = [];

  tocLinks.forEach(function (link) {
    var id = (link.getAttribute("href") || "").replace("#", "");
    var el = id && document.getElementById(id);
    if (el) {
      idToLink[id] = link;
      targets.push(el);
    }
  });

  function setActive(id) {
    tocLinks.forEach(function (l) { l.classList.remove("active"); });
    if (idToLink[id]) idToLink[id].classList.add("active");
  }

  if ("IntersectionObserver" in window && targets.length) {
    var visible = new Set();
    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) visible.add(entry.target.id);
          else visible.delete(entry.target.id);
        });
        // pick the topmost visible target
        var topmost = null;
        var topY = Infinity;
        targets.forEach(function (t) {
          if (visible.has(t.id)) {
            var y = t.getBoundingClientRect().top;
            if (y < topY) { topY = y; topmost = t.id; }
          }
        });
        if (topmost) setActive(topmost);
      },
      { rootMargin: "-80px 0px -70% 0px", threshold: 0 }
    );
    targets.forEach(function (t) { observer.observe(t); });
  }

  /* ---- 4. Mobile nav toggle ---- */
  var navToggle = document.getElementById("navToggle");
  var sidebar = document.getElementById("sidebar");
  if (navToggle && sidebar) {
    navToggle.addEventListener("click", function () {
      sidebar.classList.toggle("open");
    });
    // close after tapping a link on mobile
    sidebar.addEventListener("click", function (e) {
      if (e.target.tagName === "A" && window.innerWidth <= 980) {
        sidebar.classList.remove("open");
      }
    });
  }
})();
