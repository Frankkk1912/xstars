<h1 align="center">✨ XSTARS</h1>

<p align="center">
  <strong>Excel 内置统计分析与快速显著性出图工具</strong><br>
  <em>让数据的星光一眼可见。</em>
</p>

<p align="center">
  🔄 零切换 · 🧠 零门槛 · 💰 零成本
</p>
<p align="center">
  <a href="https://github.com/Frankkk1912/xstars/releases">📥 下载安装包</a> ·
  <a href="README.md">🇬🇧 English</a> ·
  <a href="#-快速开始">🚀 快速开始</a>
</p>

---

## 🤔 为什么选择 XSTARS？

> 🎓 组会明天下午就要开了，你终于跑完了 WB 实验，灰度值已经整理在 Excel 里。接下来你需要：打开 Prism 把数据粘贴过去、手动选统计方法、调整图表格式、导出图片再贴进 PPT…… 光是作图和统计就花了一个多小时，比做实验还累。
>
> **如果这些在 Excel 里一键就能搞定呢？**

**XSTARS** 是一款免费的 Excel 插件，能在你的电子表格内直接生成发表级图表，并自动完成统计检验。

不需要学习新软件，不需要导出数据，不需要写代码。

### 😩 科研作图的痛点

| 痛点 | 没有 XSTARS 时 |
| ------ | ------------------- |
| 🔀 工具切换 | 从 Excel 复制数据 → 粘贴到 Prism/R → 做图 → 再贴回论文 |
| 🤯 统计选择焦虑 | "该用 t 检验还是 Mann-Whitney？"—— 手动检查正态性，自己判断，祈祷没选错 |
| 💸 费用 | GraphPad Prism：学生版 ~$300/年，机构版 ~$600+。或者用盗版，承担风险 |
| 📚 学习成本 | R/Python：几周入门。Prism：又一个新界面要熟悉 |

### 💡 解决方案 —— 三个零

| | 含义 |
| --- | ------ |
| 🔄 **零切换** | 在 Excel 里选中数据 → 点击 → 图表直接出现在 Excel 中，数据不需要离开 |
| 🧠 **零门槛** | 自动选用稳健的检验、识别对照组并绘制显著性标注。不用自己选，想选也可以 |
| 💰 **零成本** | 免费开源，一个安装包搞定，不需要安装 Python，没有授权费 |

---

## 🎬 演示

### ⚡ 快速出图 — 一键生成统计图表

快速出图会重复上一次在设置窗口中运行的分析，预设、Control、Blank、内参和统计检验都相同。同一系列实验只需设置第一块板，其余每块点一次即可。

![快速出图演示](assets/quick_run.gif)

---

## ⚔️ XSTARS vs. 其他方案

| | XSTARS | GraphPad Prism | R / Python |
| --- | :---: | :---: | :---: |
| **💰 价格** | 🟢 免费 | 🔴 ~$300–600/年 | 🟢 免费 |
| **📊 在 Excel 内工作** | ✅ | ❌ | ❌ |
| **🖱️ 无需编程** | ✅ | ✅ | ❌ |
| **📦 无需安装 Python/R** | ✅（独立安装器：`.exe` / `.pkg`） | 不适用 | ❌ |
| **🤖 自动选择统计方法** | ✅ | ❌ 手动 | ❌ 手动 |
| **📐 显著性标注** | ✅ 自动 | ⚠️ 手动放置 | ❌ 需写代码 |
| **🧪 实验预设** | ✅ WB、qPCR、CCK-8、ELISA、LDH、双荧光素酶、迁移/克隆形成 | ❌ | ❌ 自己搭建 |
| **🎨 期刊匹配主题** | ✅ 3 种风格 × 3 种尺寸 × 6 套配色，功能区一点即换 | ⚠️ 有限 | ❌ 需写代码 |
| **⏱️ 上手时间** | 🟢 几分钟 | 🟡 几小时 | 🔴 几周 |

> 💬 XSTARS 并非要在所有场景下取代 Prism。它聚焦于**最常见的实验室场景**：你做完实验，数据在 Excel 里，你需要一张带有正确统计的发表级图表 —— 越快越好。

---

## ✅ 验证 — 与 R 和 GraphPad Prism 对照

统计检验和实验预设的曲线拟合用同样的数据分别在 XSTARS、R 和 GraphPad Prism 11.2 中计算，逐项比较：

| 参照 | 比较项 | 结果 |
| --- | --- | --- |
| R 4.5（rstatix、multcomp、car、mvtnorm、exactRankTests） | 401 项 p 值和统计量 | 全部一致 |
| GraphPad Prism 11.2 | 431 项 p 值、统计量和 epsilon | 全部一致 |
| GraphPad Prism 11.2，曲线拟合 | 63 项 IC50 和 4PL 参数、置信限及样本插值 | 全部一致 |
| GraphPad Prism 11.2，双因素 ANOVA（1.8 起） | 624 项平方和、F、t、P 值和行均值 | 全部一致 |
| R 4.3（car、emmeans、multcompView），双因素 ANOVA | 765 项平方和、F、p 值和字母 | 全部一致 |
| R 4.3（multcompView），字母标记 | 312 种显著性组合 | 全部一致 |
| GraphPad Prism 11.2，按实验配对的 Western blot 比值（1.8 起） | 98 项 t、F、epsilon 和 P 值（49 项，两种归一化各核一次） | 全部一致 |
| R 4.3（car），按实验配对的 Western blot 比值 | 82 项 t、F、epsilon、P 值和 Friedman 统计量（41 项，两种归一化各核一次） | 全部一致 |

- **对照范围：** Welch t 检验、Student t 检验和配对 t 检验；Mann-Whitney 和 Wilcoxon；Welch ANOVA 加 Games-Howell 或 Dunnett T3；单因素 ANOVA 加 Tukey、Dunnett、Holm-Šídák 或 Bonferroni；Kruskal-Wallis 加 Dunn；重复测量 ANOVA（Geisser-Greenhouse）加配对 t 检验；Friedman 加 Dunn。
- **精确 p 值：** 与 Prism 一样，小样本的 Mann-Whitney、Wilcoxon、Kruskal-Wallis 和 Friedman 计算精确 p 值（有结也算），样本量上限与 Prism 相同，结果中注明 p 值是精确的还是近似的。
- **实验预设：** CCK-8 的 IC50 曲线和 ELISA 的 4PL 标准曲线（含 0 标准品）与 Prism 的差别在 2e-8 以内，IC50 的 95% CI（profile likelihood，Prism 的默认区间）在 1e-12 以内。XSTARS 同时给出曲线穿过 50 % 的浓度（Prism 的 absolute IC50）和曲线中点（Prism 常用的 relative IC50）（[validation/curves](validation/curves/README.md)）。倍数变化和 ΔΔCt 有测试覆盖。
- **双因素 ANOVA（1.8 起）：** Type III 平方和、每簇内用合并误差做的比较（Tukey、Dunnett、Holm-Šídák、Bonferroni）、按估计边际均值做的簇间比较，以及两套字母，在平衡和不平衡设计上都与 R 一致（[validation/twoway](validation/twoway/README.md)、[validation/letters](validation/letters/README.md)）。GraphPad Prism 11.2 在同样的数据上给出相同的方差分析表、比较结果和行均值。只有两列时每簇只有一个比较，XSTARS 把所有簇的比较当作一个族一起校正（Šídák），与 Prism 的做法相同（[详见](validation/twoway/README.md#against-graphpad-prism)）。
- **Western blot，每行一次实验（1.8 起）：** 选 **One experiment per row** 时，比值配对 t 检验、对数比值上的重复测量 ANOVA 以及与对照的比较，无论每行除以本行对照还是除以对照均值，都与 Prism 和 R 一致。包括 a b c d 跑在 3 张膜上（膜数少于组数）的情况：R 的 car 给不出 Geisser-Greenhouse 校正，Prism 能给，结果相同（[validation/wbratio](validation/wbratio/README.md)）。
- **自行复核：** 数据、脚本、R 和 Prism 的输出以及容差见 [validation/stats](validation/stats/README.md) 和 [validation/curves](validation/curves/README.md)；测试套件会重新运行全部对照。

---

## 🧰 功能特性

### 📊 图表类型

- **柱状图（Bar）** — 均值柱状图 + 误差线（SEM / SD / 95% CI）
- **小提琴图** — 分布形态
- **箱线图（Box）** — 中位数和四分位数
- **折线图** — 各组均值连线

个体数据点在 Figure 选项卡 Chart Type 下的 **Data points** 开关里控制。勾选 **Paired** 后，每个样本的数值会用灰色细线连起来。

### 🤖 自动统计检验

不再纠结该用哪种检验！默认（Auto）与 GraphPad Prism 的默认一致：

| | 2 组 | ≥ 3 组 |
| --- | --- | --- |
| 非配对 | 非配对 t 检验 | 单因素 ANOVA + Tukey（两两比较）或 Dunnett（与对照组比较） |
| 配对 | 配对 t 检验 | 重复测量 ANOVA（Geisser-Greenhouse 校正）+ 配对 t 检验（Holm 校正） |
| WB 预设，每行一次实验 | 比值配对 t 检验（ratio paired t） | 对数上的重复测量 ANOVA + 比值配对 t 检验（Holm 校正） |

每组 3 个数时，不假设标准差相等的 Welch 检验更难发现真实差异：模拟三组数据，真实差异为 2 个标准差时，Welch 类检验检出 21 %，Tukey 检出 36 %（[validation/simulations](validation/simulations/README.md)）。各组标准差明显不同时，请选 **Parametric, unequal SD**。Shapiro-Wilk 和 Brown-Forsythe 仍会计算并写进结果，但不再用来选择检验：每组只有几个数时它们并不可靠，根据它们切换检验反而会使假阳性率失真。

**自己选择检验**：Run Analysis → Figure → **Statistics**

- **Test：** Auto、Parametric（unequal SD，即 Welch t 检验、Welch's ANOVA + Games-Howell 或 Dunnett T3）、Parametric（equal SD）或 Nonparametric（Mann–Whitney、Kruskal–Wallis + Dunn；配对时为 Wilcoxon 或 Friedman + Dunn）。
- **Post-hoc：** 只列出适用的事后检验，不提供不校正。
- **Compare：** 与对照组比较或两两比较。能认出唯一的对照组（Control、Vehicle、NC、siNC、DMSO、Mock、对照组等）或预设里选了对照组时，新图默认只比对照组，否则两两比较。只比对照组时只按这几次比较校正。
- **Paired：** 每行是一个受试对象或一次实验，任意组数都可以；有缺失值的行会剔除并在结果里注明。WB 预设里由 **Replicates are** 代替它。

结果表下方写明所用检验、是自动还是用户选择、总体检验以及正态和方差齐性检验。检验选择随图保存，但不作为默认设置；快速出图会连同上一次分析的其他设置一起重复。

显著性标注（`*`、`**`、`***`、`****` 或精确 p 值）自动绘制。✨

**字母标记（a、b、ab）**，1.8 起：在 **Annotation Format** 里选 *Letters*，每组上方标一个字母，代替连线。带有相同字母的组之间差异不显著；`a` 给均值最大的组。字母由与连线相同的校正后 p 值得出（两两比较，P < alpha），不另做检验，结果表里多一行 Letters。字母标记需要两两比较，所以 Compare 固定为两两比较。

### 🧮 分组图与双因素方差分析

![字母标记、带字母的分组图，以及同一张图用连线标注](assets/v180_grouped.png)

1.8 起，两个因素的表可以画成一张分组图。第一列放第一个因素（标签相同的行是重复），其余各列是第二个因素，然后勾选 **Run Analysis → Figure → Grouped Chart → One chart, first column = clusters**。每个标签是一簇柱子（或箱线、小提琴），每一列保持自己的颜色。

| Statistics | 做什么 | 默认用于 |
| --- | --- | --- |
| **Two-way ANOVA** | 行因素、列因素和交互作用（Type III 平方和，与 Prism 和 SPSS 相同），给出 F、P 和偏 eta 方。每簇内的各列用模型的合并误差比较，每簇是一个比较族：两两比较用 Tukey，与对照比较用 Dunnett，也可选 Holm-Šídák 或 Bonferroni。只有两列时每簇只有一个比较，所有簇的比较合成一个族一起校正（Šídák，也可选 Holm-Šídák 或 Bonferroni），与 Prism 相同。 | 普通数据 |
| **Each cluster separately** | 每簇内各自做平常的单因素分析，适用于各簇是独立实验的情况。 | WB 和 qPCR（每个蛋白或基因一簇） |

- **Letters between clusters (A, B)**，默认关闭：每簇上方加一条横线和一个大写字母，按估计边际均值比较各簇（Tukey）。交互作用显著时结果里会注明，因为这时簇间差异取决于看哪一列。
- **Swap rows and columns**：把各列画成簇、标签画成系列，比较也随之调换。
- 双因素 ANOVA 要求每个格子至少 2 个数（各格数量可以不同），只用于非配对的连续数据：Data type 设为 Ordinal 时不运行；自动识别为评分的数据照常运行，并在结果里加一条说明，指出要用秩检验可选 Each cluster separately。残差正态性和方差齐性只报告，不改变检验。不提供重复测量和三因素，Duncan 和 LSD 尚不提供。
- 结果表里有方差分析表、每簇内的比较，以及（勾选时）簇间比较。

**画布尺寸：** 在 Run Analysis → Figure 中选择：

- **Fixed size**（默认）：使用配置的宽度和高度，或期刊预设尺寸。
- **Panel（按组数定宽）：** 所有图高度相同，每组宽度相同（Narrow 0.5 in / Medium 0.7 in / Wide 0.9 in），按 100% 比例拼多图时可直接对齐。

**Y 轴：**

- **Fit brackets**（默认）：Y 轴向上延伸覆盖显著性标注，止于下一个整刻度。图片尺寸不变；比较很多时柱子会变矮。
- **Fit data（标注在上方）：** Y 轴按数据缩放，最高值约占 80%（例如最大值 8 时 Y 轴到 10）。标注从数据上方开始，可超出 Y 轴顶端；图片加高，柱子高度不受影响。

**Choose brackets…**（位于 Statistics 下）可逐个取消勾选比较。与 *Show "ns" labels* 一样，这只隐藏标注：p 值、多重比较校正和统计表仍包含全部比较。该选择随每张图保存，但不作为全局默认，因为不同数据的组名不同。

标注紧凑分层：跨度短的比较在下层，互不重叠的比较共用一层，所有选中的比较都会绘制。比较很多时会提示加高图片、隐藏 `ns` 或选择与对照组比较。隐藏 `ns` 只改变显示，不改变 p 值及多重比较校正。导出保留完整画布，不做紧密裁边。

### 🧪 实验预设

内置生物医学常用实验流程 —— 无需手动计算：

🔬 **Western Blot**

- 条带灰度值 → 倍数变化归一化
- 内参蛋白校正（如 GAPDH），逐泳道计算
- 多目标标签模式：每个蛋白独立出图，自动内参归一化。内参蛋白（GAPDH、β-actin、tubulin 等）按名称识别，也可在设置窗口中更改
- **Replicates are**（1.8 起）：表格里的每一行是什么。WB 里用它代替 **Paired**，和泳道顺序、膜的数量无关
  - **Independent samples**（默认）：每个泳道是一份独立样品，例如 C C C T T T。倍数变化相对对照组均值，检验和 1.7 相同
  - **One experiment per row**：同一行的泳道来自同一次独立实验，例如一张膜，或一张膜上 A B C D 跑三遍里的一遍。每行除以本行自己的对照（每次实验的对照都是 1），检验用比值的对数、按行配对：两组是 GraphPad Prism 的比值配对 t 检验，多组是对数上的重复测量 ANOVA。想让对照也带误差棒，选 **Divide each row by: The mean of the controls**，P 值不变；这个误差棒里也包含各次实验之间的差异（转膜、曝光）
  - 内参可以在另一张膜上，只要样品和上样方式相同。各蛋白的行顺序要一致
  - 同一份样品重复上样三次只算一个重复，请先取平均

🧬 **qPCR**

- 支持 ΔCt 或 Raw Ct 输入
- 自动计算 ΔΔCt → 2^(−ΔΔCt) 倍数变化
- 多基因标签模式，自动内参基因归一化。内参基因（GAPDH、ACTB、18S、U6 等）按名称识别，也可在设置窗口中更改

💊 **CCK-8 — 存活率 / 抑制率**（也适用于 MTT、CellTiter-Glo 等）

- 空白扣除 → 存活率 % 或抑制率 %
- 组间比较图（柱状 / 小提琴 / 箱线 / 折线）、剂量-反应曲线，可单选也可同时输出
- 浓度直接从表头读取（`0.1uM`、`10 µM`、`5 µg/mL`），nM 与 µM 可混用
- 可选 IC50 及 95% CI（三参数 Logistic，上限固定为 100%；或对数线性插值）。IC50 为曲线穿过 50% 的浓度；未达到时显示 `>100` 或 `<0.1`，不做外推。三参数拟合同时给出曲线中点（relative IC50）；两者的 CI 均为 profile likelihood 区间
- 每个浓度至少 5 孔时，可在曲线上叠加箱形图

🧫 **ELISA**

- 标准曲线拟合（4PL/线性）
- 样本浓度反算。超出标准品范围的样本显示为 `<下限` 或 `>上限`，不做外推，也不计入统计
- 支持手动输入已有拟合参数

🧪 **BCA 上样计算**（Experiment Presets → More，1.8 起）

- 先选 BSA 标准品，再选样本 OD：XSTARS 拟合曲线、反算每个样本，并给出上样表：每个样本取多少 µL 蛋白液、上样缓冲液、可选的还原剂和稀释液，让每个样本的蛋白量一致
- 可以按终浓度定量（例如 100 µL 里 2 µg/µL），也可以按每孔蛋白量（例如 15 µL 里 30 µg）；标准品单位 mg/mL 或 µg/mL；缓冲液倍数（5×、4×、6×）和稀释液（PBS、RIPA、水）都可以设
- 达不到目标浓度的样本会标出来，并给出它最高能做到的浓度；勾一个开关就能把所有样本统一到最稀样本能达到的浓度
- 每个课题组的习惯可以存成**方案文件**（`.xstars-protocol.json`，只有设置，没有数据），在 BCA 窗口的下拉框里选；点 Edit… 可以改设置，只用这一次，或者存成新方案。编辑、导入、导出、复制和删除在 **Tools → Protocols**；大家分享的方案放在 [xstars-community](https://github.com/Frankkk1912/xstars-community)。结果里写明用的是哪个方案和它的短校验码，别人能复现同样的计算（[格式说明](docs/contract/protocol-file.md)）

⚖️ **内参校正上样量**（Experiment Presets → More → Loading Control Adjustment，1.9 起）

- 第一张膜显完内参后，选中内参灰度值（扣过背景、没有过曝；一列一个样本，一行一张膜），XSTARS 给出下一块胶每个样本上多少 µL，以及补多少 1× 上样缓冲液让每个孔的体积一致
- 一张膜时 20% 以内、两张以上时 10% 以内的差异不动，因为校正会把那张膜的测量误差一起带进去；相差超过 2 倍的样本应该重新测蛋白浓度
- 可选：在同一张膜上加一组混合样本的梯度，列名写上样量（`5 µg`、`10 µg`、`20 µg`……）。灰度值会换算成 µg，内参接近饱和时也能用
- 整组一起偏高或偏低时会提醒：可能是处理改变了内参本身。下一张膜仍然用它自己的内参归一化

🧫 **更多预设**（Experiment Presets → More，1.8 起）

- **LDH 细胞毒性：** 选出自发释放（未处理细胞）和最大释放（裂解细胞）两列，有培养基空白也可以选上。细胞毒性 (%) = (样品 − 自发释放) ÷ (最大释放 − 自发释放) × 100，用两列释放的均值。最大释放和空白不画进图里
- **双荧光素酶：** 每列是一组的孔，上半是萤火虫读数，下半是同一批孔、同样顺序的海肾读数（和 WB 内参的摆法一样）。每孔先算萤火虫 ÷ 海肾，再除以对照组的平均比值，对照为 1
- **迁移 / 侵袭 / 克隆形成：** Transwell 每视野细胞数或每孔克隆数，每组一列。读数选 **Count** 按原值，**% of control** 除以对照组均值，**Wound closure**（划痕）每列上半是 0 h 的划痕面积（或宽度），下半是同一批划痕在后一个时间点的值：愈合率 (%) = (A0 − At) ÷ A0 × 100

🔁 **数据转换**（Tools → Transform Data；1.8 之前叫 Transform Only）

- 按实验预设处理数据（倍数变化、ΔΔCt、存活率 % 等），把处理后的数值写在数据下方，可以附上统计结果，不出图
- **长表 → 宽表**（1.8 起）：每次测量一行的表（一列组名、一列数值，酶标仪、R 和其他软件常这样导出）转成 XSTARS 的摆法，每组一列。第二个因素（时间点、基因型）会成为分组柱状图的第一列；编号列（小鼠、病人）让配对的数值留在同一行
- **宽表 → 长表**（1.8 起）：反过来转，可以加上重复编号，之后还能按编号配对回去

### 🔬 Western Blot — 条带定量到倍数变化

![Western Blot 演示](assets/wb.gif)

### 💊 CCK-8 — 存活率、剂量-反应曲线与 IC50

![CCK-8 演示](assets/cck8.gif)

组间比较 · 剂量-反应曲线与 IC50 · 叠加箱形图 · 抑制率：

![CCK-8 图形](assets/cck8_figures.png)

### 🧫 ELISA — 标准曲线拟合与浓度反算

![ELISA 演示](assets/elisa.gif)

### 🎨 图形风格、尺寸与配色

三个控件，在功能区的 **Figure** 组和设置窗口里都能选：

| 控件 | 选项 |
| ------ | ------ |
| **🖌️ Style** | Tint（浅色填充）· Open（只描边）· Solid（实心）· 可选 Frame 外框 |
| **📐 Size** | Paper · Standard · Slides（字号、线宽和点一起缩放） |
| **🎨 Palette** | XSTARS · Colorblind · Gray · NPG · Lancet · NEJM |

选了马上保存，下次 Run Analysis 和 Quick Run 都会用。1.6 以前做的图重画时仍保持原来的样子。

### 📤 导出

保存图表为高清**PNG**、**TIFF**、**SVG** 或 **PDF** —— 1200DPI可选，直接用于投稿。🎯

---

## 🚀 快速开始

### 方式 A：📥 安装包（推荐 —— 无需 Python）

1. 从 [Releases](https://github.com/Frankkk1912/xstars/releases) 下载 `XSTARS_v1.8.1_Windows_Excel_Setup.exe`
2. 运行安装程序 —— 自动配置 Excel 插件
3. 打开 Excel → 功能区出现 **XSTARS** 选项卡
4. 选中数据（含表头）→ 点击 **Run** 🎉

> 💡 **第一次使用？** 从 [最新 Release](https://github.com/Frankkk1912/xstars/releases/latest) 下载 `XSTARS_Templates_v1.8.1.xlsx`，里面已预置了覆盖所有图表类型和实验预设的示例数据——在任意 Sheet 上直接点击 Run，即可看到 XSTARS 的完整效果。

### 方式 B：📑 Windows WPS Office 支持

XSTARS 现已提供面向 **WPS 电子表格** 的独立发行版本：

- **正式支持**：WPS Office 365 / 12.x 64 位（专业版、商业版、政企版、教育高级版）。
- **个人版**：作为 Beta 预览支持。
- **完全离线运行**：仅监听本地回环端口（`127.0.0.1`），无任何云端依赖或外网连接。
- 完整安装与配置流程参见 [WPS 版安装与使用指南](docs/wps-installation.md)（使用 `XSTARS_v1.8.1_Windows_WPS_Setup.exe`）。

### macOS：📦 安装包（推荐 —— 无需 Python）

在 Apple Silicon Mac 上下载 `XSTARS_v1.8.1_macOS_Excel_Setup.pkg`，双击后按安装向导操作。用户级安装包已内置 Python 3.12、全部依赖、Excel 启动加载项和 xlwings 桥接，无需准备 Python 环境或手工导入 VBA。系统要求、未签名包放行方式和卸载说明见 [macOS 安装器指南](docs/macos-installer.md)。不支持 WPS for Mac。

#### macOS 开发者模式（源码调试备选）

源码开发或调试仍可使用原有的 Python 3.10+ 虚拟环境与 RunPython 流程。完整环境配置、权限和 Ribbon 重建步骤见 [macOS 开发者模式指南](docs/macos-developer-setup.md)。

### 方式 C：🛠️ 开发者安装（需要 Python）

```bash
git clone https://github.com/Frankkk1912/xstars.git
cd xstars
pip install -e ".[dev]"
xlwings addin install
```

`pip install -e ".[dev]"` 会同时安装 `excel` 附加依赖（xlwings 与 ttkbootstrap）、pytest 和安装器测试工具。然后打开 `.xlsm` 工作簿并添加 VBA 回调 —— 参见 [ribbon/README.md](ribbon/README.md)。

### 从 PyPI 安装（Python 用户）

几乎所有用户都应该使用 [GitHub Releases](https://github.com/Frankkk1912/xstars/releases) 上的安装包。安装包已内置 Python 和表格插件。只有在自己的 Python 环境里使用统计与作图引擎时，才从 PyPI 安装：

```bash
pip install xstars
pip install "xstars[excel]"
```

`xstars` 只安装统计和作图依赖。`xstars[excel]` 额外安装 xlwings 和 ttkbootstrap，供 Excel/WPS 界面使用。可运行的简短示例见 [README.pypi.md](README.pypi.md)。

从 1.7.0 起，其他程序通过 `xstars.api` 调用 XSTARS（1.x 内保持稳定：`api.analyze(table, "wb", plot=False)`）。公开接口、保存的图里带的数据指纹、XLUMEN 也会跑的契约测试，见[契约文档](docs/contract/README.md)。

保存的图可以追溯回数据，不需要打开 Excel：`xstars verify 图.png 工作簿.xlsx` 会给出这张图的数据所在的工作表和区域，`--search 文件夹` 可以找出是哪个工作簿（[说明](docs/contract/verify.md)）。

从 1.8.0 起，AI agent 可以通过 MCP 服务把 XSTARS 当作工具直接调用：`pip install "xstars[mcp]"`，再在 Claude、Cursor 等 MCP 客户端里加上 `xstars mcp`。agent 拿到的是 XSTARS 选的检验、P 值、Methods 段落和图，而不是自己算出来的数。从 1.8.1 起，它还能像功能区按钮一样直接在打开的 Excel 工作簿里分析，并可以用 `xstars mcp install` 加进 Claude 桌面应用（[配置与工具说明](docs/mcp.md)）。

---

## 📋 数据格式

以**宽格式**组织数据 —— 每列为一组，每行为一个重复：

| Control | Treatment A | Treatment B |
|---------|-------------|-------------|
| 1.2     | 2.3         | 3.1         |
| 1.4     | 2.1         | 2.9         |
| 1.1     | 2.5         | 3.3         |

多目标实验（WB/qPCR 标签模式）在第一列添加标签：

| Label  | Control | Treatment A | Treatment B |
|--------|---------|-------------|-------------|
| EGFR   | 1.2     | 2.3         | 3.1         |
| EGFR   | 1.4     | 2.1         | 2.9         |
| GAPDH  | 1.0     | 1.0         | 1.1         |
| GAPDH  | 1.1     | 0.9         | 1.0         |

同样的排法也用于两个因素的分组图（在设置里勾选 **Grouped Chart**）：第一列是一个因素，其余各列是另一个因素，标签相同的行是重复。标签可以是数字（天数、剂量）；第一列是数字时，只有勾选了 Grouped Chart 才把它当作标签：

| Time  | Control | Low | High |
|-------|---------|-----|------|
| Day 1 | 1.0     | 1.4 | 1.9  |
| Day 1 | 1.1     | 1.3 | 1.8  |
| Day 3 | 1.1     | 2.0 | 2.7  |
| Day 3 | 1.0     | 2.1 | 2.5  |

选中范围（含表头）→ 点击 Run，搞定。✅

---

## ⚙️ 设置

所有选项通过选项卡式对话框配置：

| 选项卡 | 内容 |
| -------- | ------ |
| **🧪 预设** | 实验类型（WB / qPCR / CCK-8 / ELISA / LDH / 双荧光素酶 / 迁移）及专属选项 |
| **📐 统计** | 数据类型、检验、事后检验、比较方式、配对、标注格式（星号、p 值或字母） |
| **⚡ Figure** | 图表类型、数据点、误差线、标题、纵轴标签、分组图 |
| **🎨 主题** | Style · Frame · Bracket feet · Size · Palette（也可在功能区的 Figure 菜单里选） |
| **📤 导出** | 输出格式、DPI、文件路径 |

设置跨会话持久化，保存在 `~/.xstars/settings.json`。💾

---

## 📌 系统要求

- 🪟 **Windows**：Microsoft Excel；安装包模式无其他要求（`.exe` 已打包所有依赖），开发者模式需 Python ≥ 3.10
- 🍎 **macOS 安装包模式**：Apple Silicon（`arm64`）、macOS 14+、Microsoft Excel for Mac 2016+；`.pkg` 已内置 Python 与全部运行时依赖，详见 [docs/macos-installer.md](docs/macos-installer.md)
- 🍎 **macOS 开发者模式**：源码调试需 Microsoft Excel for Mac 2016+ 和 Python ≥ 3.10，详见 [docs/macos-developer-setup.md](docs/macos-developer-setup.md)（不支持 WPS for Mac）

---

## 🤝 参与贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

[MIT](LICENSE) — 可免费用于学术和商业用途。

---

<p align="center">
  <sub>⭐ XSTARS · Excel-based Statistics Tool for Analysis, Rapid Significance · 让数据的星光一眼可见。</sub>
</p>
