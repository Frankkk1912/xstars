# Install

## Option A: 📥 Installer (Recommended — no Python needed)

1. Download `XSTARS_Setup.exe` from [Releases](https://github.com/Frankkk1912/xstars/releases)
2. Run the installer — it sets up the Excel add-in automatically
3. Open Excel → you'll see the **XSTARS** tab in the ribbon
4. Select your data (with headers) → click **Run** 🎉

> 💡 **New to XSTARS?** Download `XSTARS_Templates_v1.6.0.xlsx` from the [latest release](https://github.com/Frankkk1912/xstars/releases/latest) for ready-to-run example datasets covering every chart type and experiment preset — just click Run on any sheet to see XSTARS in action.

## Option B: 📑 WPS Office Support (Windows)

XSTARS provides a standalone distribution for **Kingsoft WPS Spreadsheet**:

- **Official Support**: WPS 365 / 12.x 64-bit (Professional, Commercial, Enterprise, and Education editions).
- **Personal Edition**: Supported as Beta preview.
- **Offline & Secure**: Runs entirely on local loopback (`127.0.0.1`) without external network dependencies.
- See the [WPS Installation & User Guide](https://github.com/Frankkk1912/xstars/blob/main/docs/wps-installation.md) for full setup instructions (`XSTARS_WPS_Setup.exe`).

## macOS: 📦 Installer (Recommended — no Python needed)

On an Apple Silicon Mac, download `XSTARS_MacOS_Setup_v1.6.0.pkg`, double-click it, and follow Installer. The per-user package includes Python 3.12, all dependencies, the Excel startup add-in, and the xlwings bridge—there is no Python environment or manual VBA import to prepare. See the [macOS Installer Guide](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-installer.md) for requirements, unsigned-package release options, and uninstall instructions. WPS for Mac is not supported.

#### macOS Developer Mode (source-debugging fallback)

For source development or debugging, the existing Python 3.10+ virtual-environment and RunPython workflow remains available. Follow the complete setup, permissions, and Ribbon reconstruction steps in the [macOS Developer-Mode Guide](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-developer-setup.md).

## Option C: 🛠️ Developer Setup (Python required)

```bash
git clone https://github.com/Frankkk1912/xstars.git
cd xstars
pip install -e ".[dev]"
xlwings addin install
```

`pip install -e ".[dev]"` includes the `excel` extra (xlwings and ttkbootstrap), pytest, and the installer test tools. Then open your `.xlsm` workbook and add the VBA callbacks — see [ribbon/README.md](https://github.com/Frankkk1912/xstars/blob/main/ribbon/README.md).

## Install from PyPI (Python users)

The installers on [GitHub Releases](https://github.com/Frankkk1912/xstars/releases) are what almost everyone should use. They bundle Python and the spreadsheet add-in. Install from PyPI only when you want the statistics and plotting engine in your own Python environment:

```bash
pip install xstars
pip install "xstars[excel]"
```

`xstars` installs the stats and figure stack only. `xstars[excel]` adds xlwings and ttkbootstrap for the Excel/WPS UI. A short working example is in [README.pypi.md](https://github.com/Frankkk1912/xstars/blob/main/README.pypi.md).

## Requirements

- 🪟 **Windows**: Microsoft Excel; Installer mode needs nothing else (the `.exe` bundles everything), Dev mode needs Python ≥ 3.10
- 🍎 **macOS installer mode**: Apple Silicon (`arm64`), macOS 14+, and Microsoft Excel for Mac 2016+; the `.pkg` includes Python and all runtime dependencies—see [docs/macos-installer.md](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-installer.md)
- 🍎 **macOS developer mode**: Microsoft Excel for Mac 2016+ and Python ≥ 3.10 for source debugging; see [docs/macos-developer-setup.md](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-developer-setup.md) (WPS for Mac is not supported)
