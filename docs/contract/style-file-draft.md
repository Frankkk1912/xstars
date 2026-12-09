# Style file, draft (internal)

**Not a public format.** Only XSTARS and XLUMEN read or write it, and it may
change in any release until it is published with the XSTARS 2.0 import and
export window. Code: `xstars/style_file.py`.

## Why

XLUMEN will draw statistics charts itself (through `xstars.api`). A style
file lets those charts look like the ones a lab makes in Excel, without
copying settings by hand.

## What it holds

How figures look, never what is analyzed: no tests, presets, groups,
labels or titles.

```json
{
  "format": "xstars-style",
  "version": "0-draft",
  "look_version": "1.6",
  "figure": {
    "chart_type": "bar_scatter", "error_bar": "sem",
    "figure_style": "tint", "frame": false, "figure_size": "standard",
    "canvas_mode": "fixed", "bar_width": "medium", "y_axis_scale": "fit_brackets",
    "fig_width": 4.0, "fig_height": 3.5,
    "show_ns": true, "bracket_feet": false, "annotation_format": "stars"
  },
  "colors": {"journal_palette": "xstars", "palette": ["#8C8C8C", "..."]}
}
```

## Reading rules

- `format` must be `xstars-style`; anything else is refused.
- Unknown sections and keys are skipped and listed, so a newer file opens.
- A value this XSTARS does not know (a new enum value, a bad color, a size
  outside 0.5 to 30 inches) keeps the current setting and is listed.
- `look_version` picks the drawing rules, as for saved figures.

## Open questions before 2.0

- Fonts: name a font family, or keep following the size presets?
- Custom colors per group name (Control always gray) vs. a palette list.
- Whether a style may carry the dialog's default chart type.
- File extension (`.xstyle`?) and where official presets live.
