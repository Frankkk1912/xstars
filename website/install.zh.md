# 安装

## 方式 A：📥 安装包（推荐 —— 无需 Python）

1. 从 [Releases](https://github.com/Frankkk1912/xstars/releases) 下载 `XSTARS_Setup.exe`
2. 运行安装程序 —— 自动配置 Excel 插件
3. 打开 Excel → 功能区出现 **XSTARS** 选项卡
4. 选中数据（含表头）→ 点击 **Run** 🎉

> 💡 **第一次使用？** 从 [最新 Release](https://github.com/Frankkk1912/xstars/releases/latest) 下载 `XSTARS_Templates_v1.6.0.xlsx`，里面已预置了覆盖所有图表类型和实验预设的示例数据——在任意 Sheet 上直接点击 Run，即可看到 XSTARS 的完整效果。

## 方式 B：📑 Windows WPS Office 支持

XSTARS 现已提供面向 **WPS 电子表格** 的独立发行版本：

- **正式支持**：WPS Office 365 / 12.x 64 位（专业版、商业版、政企版、教育高级版）。
- **个人版**：作为 Beta 预览支持。
- **完全离线运行**：仅监听本地回环端口（`127.0.0.1`），无任何云端依赖或外网连接。
- 完整安装与配置流程参见 [WPS 版安装与使用指南](https://github.com/Frankkk1912/xstars/blob/main/docs/wps-installation.md)（使用 `XSTARS_WPS_Setup.exe`）。

## macOS：📦 安装包（推荐 —— 无需 Python）

在 Apple Silicon Mac 上下载 `XSTARS_MacOS_Setup_v1.6.0.pkg`，双击后按安装向导操作。用户级安装包已内置 Python 3.12、全部依赖、Excel 启动加载项和 xlwings 桥接，无需准备 Python 环境或手工导入 VBA。系统要求、未签名包放行方式和卸载说明见 [macOS 安装器指南](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-installer.md)。不支持 WPS for Mac。

#### macOS 开发者模式（源码调试备选）

源码开发或调试仍可使用原有的 Python 3.10+ 虚拟环境与 RunPython 流程。完整环境配置、权限和 Ribbon 重建步骤见 [macOS 开发者模式指南](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-developer-setup.md)。

## 方式 C：🛠️ 开发者安装（需要 Python）

```bash
git clone https://github.com/Frankkk1912/xstars.git
cd xstars
pip install -e ".[dev]"
xlwings addin install
```

`pip install -e ".[dev]"` 会同时安装 `excel` 附加依赖（xlwings 与 ttkbootstrap）、pytest 和安装器测试工具。然后打开 `.xlsm` 工作簿并添加 VBA 回调 —— 参见 [ribbon/README.md](https://github.com/Frankkk1912/xstars/blob/main/ribbon/README.md)。

## 从 PyPI 安装（Python 用户）

几乎所有用户都应该使用 [GitHub Releases](https://github.com/Frankkk1912/xstars/releases) 上的安装包。安装包已内置 Python 和表格插件。只有在自己的 Python 环境里使用统计与作图引擎时，才从 PyPI 安装：

```bash
pip install xstars
pip install "xstars[excel]"
```

`xstars` 只安装统计和作图依赖。`xstars[excel]` 额外安装 xlwings 和 ttkbootstrap，供 Excel/WPS 界面使用。可运行的简短示例见 [README.pypi.md](https://github.com/Frankkk1912/xstars/blob/main/README.pypi.md)。

## 系统要求

- 🪟 **Windows**：Microsoft Excel；安装包模式无其他要求（`.exe` 已打包所有依赖），开发者模式需 Python ≥ 3.10
- 🍎 **macOS 安装包模式**：Apple Silicon（`arm64`）、macOS 14+、Microsoft Excel for Mac 2016+；`.pkg` 已内置 Python 与全部运行时依赖，详见 [docs/macos-installer.md](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-installer.md)
- 🍎 **macOS 开发者模式**：源码调试需 Microsoft Excel for Mac 2016+ 和 Python ≥ 3.10，详见 [docs/macos-developer-setup.md](https://github.com/Frankkk1912/xstars/blob/main/docs/macos-developer-setup.md)（不支持 WPS for Mac）
