# toolproxy documentation site

This folder contains a **static, self-contained documentation website** for
[toolproxy](https://pypi.org/project/toolproxy/). It is hand-written
HTML + CSS + vanilla JS — there is **no build step** and **no runtime
dependencies** (no npm, no mkdocs, no frameworks).

## Files

| File | Purpose |
|---|---|
| `index.html` | The full landing + documentation page |
| `style.css` | Responsive stylesheet (light/dark via `prefers-color-scheme`) |
| `script.js` | TOC scroll-spy, mobile nav toggle, code copy buttons |
| `.nojekyll` | Empty file that tells GitHub Pages to **skip Jekyll** processing |

The only external resources loaded are CDN `<link>`/`<script>` tags for a web
font (Google Fonts) and a syntax highlighter (highlight.js from cdnjs).
Everything else is local.

## Enabling GitHub Pages

1. Push this repository to GitHub.
2. Go to **Settings → Pages**.
3. Under **Source**, choose **Deploy from a branch**.
4. Select branch **`main`** (or `master`) and folder **`/docs`**.
5. Click **Save**. After a minute the site will be live at
   `https://<your-username>.github.io/<repo-name>/`.

Because `.nojekyll` is present, GitHub Pages serves the files exactly as-is
without running Jekyll.

## Local preview

Just open `index.html` in a browser, or serve the folder with any static
server, for example:

```bash
python -m http.server 8000 --directory docs
# then open http://localhost:8000
```
