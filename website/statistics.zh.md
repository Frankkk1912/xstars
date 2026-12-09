# 统计检验

不再纠结该用哪种检验！默认（Auto）与 GraphPad Prism 的默认一致：

| | 2 组 | ≥ 3 组 |
| --- | --- | --- |
| 非配对 | 非配对 t 检验 | 单因素 ANOVA + Tukey（两两比较）或 Dunnett（与对照组比较） |
| 配对 | 配对 t 检验 | 重复测量 ANOVA（Geisser-Greenhouse 校正）+ 配对 t 检验（Holm 校正） |

每组 3 个数时，不假设标准差相等的 Welch 检验更难发现真实差异：模拟中只检出 21 % 的真实两两差异，而 Tukey 为 36 %。各组标准差明显不同时，请选 **Parametric, unequal SD**。Shapiro-Wilk 和 Brown-Forsythe 仍会计算并写进结果，但不再用来选择检验：每组只有几个数时它们并不可靠，根据它们切换检验反而会使假阳性率失真。

**自己选择检验**：Run Analysis → Figure → **Statistics**

- **Test：** Auto、Parametric（unequal SD，即 Welch t 检验、Welch's ANOVA + Games-Howell 或 Dunnett T3）、Parametric（equal SD）或 Nonparametric（Mann–Whitney、Kruskal–Wallis + Dunn；配对时为 Wilcoxon 或 Friedman + Dunn）。
- **Post-hoc：** 只列出适用的事后检验，不提供不校正。
- **Compare：** 与对照组比较或两两比较。能认出唯一的对照组（Control、Vehicle、NC、siNC、DMSO、Mock、对照组等）或预设里选了对照组时，新图默认只比对照组，否则两两比较。只比对照组时只按这几次比较校正。
- **Paired：** 每行是一个受试对象或一次实验，任意组数都可以；有缺失值的行会剔除并在结果里注明。

结果表下方写明所用检验、是自动还是用户选择、总体检验以及正态和方差齐性检验。检验选择随图保存，但不作为默认设置；快速出图会连同上一次分析的其他设置一起重复。

显著性标注（`*`、`**`、`***`、`****` 或精确 p 值）自动绘制。✨

**画布尺寸：** 在 Run Analysis → Figure 中选择：

- **Fixed size**（默认）：使用配置的宽度和高度，或期刊预设尺寸。
- **Panel（按组数定宽）：** 所有图高度相同，每组宽度相同（Narrow 0.5 in / Medium 0.7 in / Wide 0.9 in），按 100% 比例拼多图时可直接对齐。

**Y 轴：**

- **Fit brackets**（默认）：Y 轴向上延伸覆盖显著性标注，止于下一个整刻度。图片尺寸不变；比较很多时柱子会变矮。
- **Fit data（标注在上方）：** Y 轴按数据缩放，最高值约占 80%（例如最大值 8 时 Y 轴到 10）。标注从数据上方开始，可超出 Y 轴顶端；图片加高，柱子高度不受影响。

**Choose brackets…**（位于 Statistics 下）可逐个取消勾选比较。与 *Show "ns" labels* 一样，这只隐藏标注：p 值、多重比较校正和统计表仍包含全部比较。该选择随每张图保存，但不作为全局默认，因为不同数据的组名不同。

标注紧凑分层：跨度短的比较在下层，互不重叠的比较共用一层，所有选中的比较都会绘制。比较很多时会提示加高图片、隐藏 `ns` 或选择与对照组比较。隐藏 `ns` 只改变显示，不改变 p 值及多重比较校正。导出保留完整画布，不做紧密裁边。
