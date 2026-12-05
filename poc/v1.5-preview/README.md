# v1.5 look preview (prototype)

The scripts behind the "XSTARS v1.5 出图预览" page, written on 2026-12-01 while the
v1.5/v1.6 chart look was being decided. They are a sketch, not package code: `look.py`
draws bar, violin, box, line and dose-response figures with the agreed look, and
`build.py` turns them into a page where style, size, palette and frame can be switched,
with v1.4 figures beside them.

The original scratch folder was cleared. These files were rebuilt from the session
transcript by replaying every command that wrote or changed them, in order. The default
figure on the rebuilt page is byte-identical to the one on the published page.

## Run

```sh
sh poc/v1.5-preview/make.sh
```

It needs the repo's `.venv` (or `PYTHON=...`), extracts XSTARS 1.4.0 (`41b0a78`) into
`v14/`, and writes `page/index.html`. macOS fonts are assumed (Arial, Hiragino Sans GB).

## Files

- `look.py`: the prototype. `Look(style, size, pal, frame, violin, lines, soft, bracket)`;
  defaults are the decisions: tinted fill, standard size, XSTARS palette, violin with
  median + dashed quartiles, lines one shade darker than the fill, dark-gray axes,
  plain bracket lines, width by group count.
- `batch.py`, `batch_enc.py`, `build.py`, `page.html.tpl`: the page.
- `current.py`, `stress.py`: the v1.4 figures shown for comparison.
- `vio.py`, `lines.py`, `br.py`, `two2.py`: the option sheets shown while deciding
  (violin marks, line colors, bracket ends, two-group widths).

## Difference from the published page

The published page's switchable figures were rendered before the last two changes
(bracket option and width by group count). `make.sh` renders them with the final
`look.py`, so in the switchable part two-group and long-name figures are narrower.
The new figures in the comparison rows below it are the same as published; the v1.4
figures beside them jitter their points at random, so the dots move a little each run.
