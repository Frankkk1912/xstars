# 验证

统计检验和实验预设的曲线拟合用同样的数据分别在 XSTARS、R 和 GraphPad Prism 11.2 中计算，逐项比较：

| 参照 | 比较项 | 结果 |
| --- | --- | --- |
| R 4.5（rstatix、multcomp、car、mvtnorm、exactRankTests） | 401 项 p 值和统计量 | 全部一致 |
| GraphPad Prism 11.2 | 431 项 p 值、统计量和 epsilon | 全部一致 |
| GraphPad Prism 11.2，曲线拟合 | 63 项 IC50 和 4PL 参数、置信限及样本插值 | 全部一致 |

- **对照范围：** Welch t 检验、Student t 检验和配对 t 检验；Mann-Whitney 和 Wilcoxon；Welch ANOVA 加 Games-Howell 或 Dunnett T3；单因素 ANOVA 加 Tukey、Dunnett、Holm-Šídák 或 Bonferroni；Kruskal-Wallis 加 Dunn；重复测量 ANOVA（Geisser-Greenhouse）加配对 t 检验；Friedman 加 Dunn。
- **精确 p 值：** 与 Prism 一样，小样本的 Mann-Whitney、Wilcoxon、Kruskal-Wallis 和 Friedman 计算精确 p 值（有结也算），样本量上限与 Prism 相同，结果中注明 p 值是精确的还是近似的。
- **实验预设：** CCK-8 的 IC50 曲线和 ELISA 的 4PL 标准曲线（含 0 标准品）与 Prism 的差别在 2e-8 以内，IC50 的 95% CI（profile likelihood，Prism 的默认区间）在 1e-12 以内。XSTARS 同时给出曲线穿过 50 % 的浓度（Prism 的 absolute IC50）和曲线中点（Prism 常用的 relative IC50）（[validation/curves](https://github.com/Frankkk1912/xstars/blob/main/validation/curves/README.md)）。倍数变化和 ΔΔCt 有测试覆盖。
- **自行复核：** 数据、脚本、R 和 Prism 的输出以及容差见 [validation/stats](https://github.com/Frankkk1912/xstars/blob/main/validation/stats/README.md) 和 [validation/curves](https://github.com/Frankkk1912/xstars/blob/main/validation/curves/README.md)；测试套件会重新运行全部对照。
