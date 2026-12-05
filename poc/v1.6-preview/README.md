# v1.6 look: comparison and preview scripts

Scratch scripts from the v1.6 look session (2026-12-05), saved here because their
temporary folder would be cleared. Not package code.

- `build_v16.py REPO OUTDIR`: renders the figures of the v1.6 preview page
  (https://claude.ai/artifact/LAWVqDy5XU4ofJoboYQo8v) with the XSTARS code in REPO.
  `v16_tpl.html` is its page template.
- `cmp.py`: renders the nine "preview / new" pairs of the comparison page
  (https://claude.ai/artifact/VTqmxEpu5krgPJJwiyaN3c); `compare_tpl.html` is its template.
- `base15.py`: checks that figures drawn with the 1.5 look stay byte-identical.
- `preview_data.json`, `data_bar.json`, `data_box.json`: data read back from the
  v1.5 preview's pixels. The exact data and drawing code of that preview are now in
  `poc/v1.5-preview/look.py` (recovered on main's side, branch
  `claude/project-thread-7979ms`); prefer them over the read-back data.
