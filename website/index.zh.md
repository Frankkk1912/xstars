---
hide: [navigation, toc]
---

# XSTARS { .xs-hero-title }

<p class="xs-tagline">在 Excel 里一键做出带正确统计的发表级图表。</p>

<p class="xs-sub">免费的 Excel / WPS 插件。选中数据、点击 Run，就能得到带显著性标注、可以直接投稿的图，全程不离开表格。</p>

[下载安装包 :material-download:](https://github.com/Frankkk1912/xstars/releases/latest){ .md-button .md-button--primary }
[安装指南](install.md){ .md-button }
[观看演示 :material-youtube:](https://youtu.be/RYQnUziHH7Q){ .md-button }

<p class="xs-sub">每个<a href="https://github.com/Frankkk1912/xstars/releases/latest">版本</a>都提供 Windows（Excel 或 WPS）和 macOS 安装包以及示例工作簿。Python：<code>pip install xstars</code></p>

![快速出图：一键生成统计图表](assets/quick_run.gif){ .xs-shot }

<div class="grid cards" markdown>

-   :material-swap-horizontal-bold:{ .lg } **零切换**

    ---

    在 Excel 里选中数据、点击，图就出现在 Excel 里。数据不用导出。

-   :material-brain:{ .lg } **零门槛**

    ---

    自动选择稳健的检验、识别对照组、画好显著性标注。你可以不选，也可以自己选。

-   :material-currency-usd-off:{ .lg } **零成本**

    ---

    免费开源（MIT）。Windows 和 macOS 各一个安装包，不需要 Python，没有授权费。

</div>

## 为每周都在做的实验而设计

<div class="grid cards" markdown>

-   **:material-test-tube: Western blot 与 qPCR**

    内参蛋白或内参基因归一化，倍数变化和 ΔΔCt，每个靶点一张图。

-   **:material-flask: CCK-8 与 ELISA**

    存活率、带 IC50 和 95 % 置信区间的剂量-反应曲线，4PL 标准曲线与浓度反算。

-   **:material-chart-bar: 柱状图、小提琴图、箱线图、折线图**

    散点、配对连线，SEM、SD 或 95 % CI，三种风格、三种尺寸、六套期刊配色。

-   **:material-export: 直接投稿**

    导出 PNG、TIFF、SVG 或 PDF，最高 1200 DPI。

</div>

[查看实验预设](presets.md){ .md-button }

## 与 R 和 GraphPad Prism 逐一对照

XSTARS 的每种检验都在相同数据上与 R 4.5 和 GraphPad Prism 11.2 做了比对：与 R 比对 401 个 p 值，与 Prism 比对 431 个，另有 63 个曲线拟合参数，全部一致。数据和脚本公开，可以自己复核。

[验证方法](validation.md){ .md-button }

## 与其他方案对比

| | XSTARS | GraphPad Prism | R / Python |
| --- | :---: | :---: | :---: |
| 价格 | 免费 | 约 $300–600 / 年 | 免费 |
| 在 Excel 内使用 | ✅ | ❌ | ❌ |
| 无需编程 | ✅ | ✅ | ❌ |
| 自动选择检验 | ✅ | ❌ | ❌ |
| 显著性标注 | 自动 | 手动 | 写代码 |
| 实验预设（WB、qPCR、CCK-8、ELISA） | ✅ | ❌ | 自己搭 |
| 上手时间 | 几分钟 | 几小时 | 几周 |

XSTARS 不打算在所有场景替代 Prism。它专注最常见的情况：实验做完了，数据在 Excel 里，现在就需要一张统计正确、好看的图。
