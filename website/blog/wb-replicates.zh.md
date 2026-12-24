---
title: 'WB 上样方式不同，XSTARS 如何做对统计分析？'
description: '对照都是 1，还能做 t 检验吗？聊聊 XSTARS 1.8 的 WB 统计。'
---

# WB 上样方式不同，XSTARS 如何做对统计分析？

对照都是 1，还能做 t 检验吗？聊聊 XSTARS 1.8 的 WB 统计。
{ .xs-sub }

跑完 WB、导出一排灰度值，我以前也经常卡在同一个地方：这组数据到底该选哪种统计方法？

最顺手的做法，通常是先把每次实验都除以自己的对照，让 Control 全变成 `1, 1, 1`，再直接拿去和处理组做普通 t 检验。表面上看消掉了批次差异，其实很容易导致假阳性膨胀——那三个 `1` 是除出来的常数，方差直接归零，自由度还多算了一倍，本来模棱两可的差别，P 值就这样被压低，硬算出了显著性。

反过来也有另一种错法：明明是按批次配对的实验，却被当成独立样本去算，批次波动全进了误差里，真实存在的药效反而被掩盖了。

因此，不同的上样方式并不仅仅是实验者个人的偏好，更关键的在于其对应不同的统计方法，选对选错，结果可能差着一个数量级。

<figure markdown="span">
[![同一组三次实验的数据：拿 1、1、1 做 t 检验 P = 0.0002，当成独立样品 P = 0.06，按实验配对 P = 0.004](img/wb-lead.png)](img/wb-lead.png)
<figcaption>同一组合成数据（三次实验，对照和加药），三种算法给出的 P 值。</figcaption>
</figure>

---

现在，升级到 XSTARS 1.8 后，XSTARS 开始帮你做对这一切。打开 WB 预设后会发现里面多了一个选项：`Replicates are`，允许你在 **Independent samples** 和 **One experiment per row** 之间选择。

<figure markdown="span">
[![XSTARS 窗口的 WB 预设，左边选中 Independent samples，右边选中 One experiment per row](img/wb-dialog.png)](img/wb-dialog.png)
<figcaption>图 1. XSTARS 窗口里的 WB 预设。选 One experiment per row 后，下面会多出 Divide each row by。</figcaption>
</figure>

很遗憾，XSTARS 仍然不能<del>，且永远不会</del>自动判断这个选项，因为导进表格的终究只是一堆数值，看不出泳道是否来自同一份样品（技术重复 vs 生物学重复），哪几次处理又是分开做的，这些只有你才能确定。

> Update: 条带如果是在 XLUMEN 里定量的话，哪张膜对应哪次实验，定量的时候就已经记下了。现在的版本遇到一张膜一次实验，导出时会直接告诉你在 XSTARS 里该选哪一项；其余的上样方式，下一版也补上。

不过，我们已经极大简化了这一判断流程，标准其实只有一条：**同一行里的对照和处理，是不是来自同一次实验？** 是，选 `One experiment per row`；不是，选 `Independent samples`。

<figure markdown="span">
[![流程图：先问同一份样品是否上了不止一次，再问同一行的对照和处理是否来自同一次实验，由此选择 Independent samples 或 One experiment per row](img/wb-flow.png)](img/wb-flow.png)
<figcaption>图 2. 怎么选：先排除技术重复，再看同一行是不是同一次实验。</figcaption>
</figure>

## 为什么要这么设置？

我对比了 WB 常用的几款软件，发现多数停在条带定量和内参校正，而关键的重复样本如何比较，却仍要自己另外算：

| 软件 | 内参校正 | 重复之间的统计 |
| --- | --- | --- |
| [ImageJ / Fiji](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | 没有内置，自己算 | 没有内置 |
| [Image Lab、iBright](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | 内置 | 标准流程里没有 |
| [Empiria Studio](https://www.licorbio.com/empiria-studio) | 内置 | 给出 SD 和 %CV；官网提到统计分析，没写明用什么检验 |
| [IOCBIO Gel](https://link.springer.com/article/10.1186/s12915-023-01734-8) | 用各张胶共有的参考样品校正 | 导出后自己算，作者用的是 R |
| [BandQuant](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | 内置 | 有分组统计，论文没写明是否按实验配对 |
| [GraphPad Prism](https://www.graphpad.com/guides/prism/latest/statistics/stat_how_to_ratio_t_test.htm) | 没有 WB 预设，自己算 | 检验齐全，自己选 |

ImageJ、Image Lab、iBright 和 BandQuant 依据 BandQuant 论文里的对比表 [1]，IOCBIO Gel 依据其论文 [2]，其余依据各自的官网或文档。

而更纯粹的统计软件，如 Prism 甚至不会问这个问题，因为它没有 WB 预设。内参校正和除以对照都要自己一步步做，检验也要自己选。尽管按实验配对的算法 Prism 都有（两组是 ratio paired t test，三组以上要先把比值取对数，再做重复测量方差分析），但很现实的问题是，用户得自己知道该用它们。不知道的话，很容易就拿 control 组归一化的“1, 1, 1” 和处理组做了普通 t 检验。这样做低估了误差，无疑会让差异看上去比实际更显著，使得 P 值明显偏小（图 3），这种假阳性错误在期刊中也被明确拒绝。如 British Journal of Pharmacology 的统计指南表明：对照归一之后没有误差的数据，不能做 t 检验、方差分析这类参数检验 [3]。

<figure markdown="span">
[![同一组数据，用 1, 1, 1 做普通 t 检验 P = 0.0002，用比值配对 t 检验 P = 0.004](img/wb-ones.png)](img/wb-ones.png)
<figcaption>图 3. 同一组合成数据，两种检验的结果。只比较对照和 Drug_A，没有做多重比较校正。</figcaption>
</figure>

### 🤔 一条条带灰度值包含了哪些差异？

决定一条条带的灰度值强弱，从来都不仅仅是真实药效的差异。同样的样品换一天跑、换一张膜，整排条带都可能集体变亮或者变暗。如果我们把灰度值拆开看，里面至少混杂着四样东西：

- **真实的药效**：我们唯一想要确定并比较的那一项。
- **上样量**：各孔实际上了多少蛋白，通常可以由内参来校正。
- **批次的系统性差异**：细胞状态、电泳、转膜、抗体孵育、曝光时间，往往让同一次实验的条带一起变亮或变暗。
- **随机误差**：样品之间的个体差异，加上移液、转膜不匀这类波动。没法扣掉，只能靠重复去估计，再交给统计检验判断（P 值是否显著）。

<figure markdown="span">
[![膜上看到的条带（总差异）等于真实药效、上样量、批次系统性差异和随机误差四项相乘，每项各配示意条带和处理办法](img/wb-parts.png)](img/wb-parts.png)
<figcaption>图 4. 一条条带的灰度值里混着的四样东西，以及各自怎么处理。条带为示意。</figcaption>
</figure>

我们可以靠 BCA 总蛋白定量和内参灰度值来控制第二项，但真正麻烦的是该如何扣掉批次之间的系统差异。一旦混淆，要么批次差异被当成误差，药效被淹没；要么误差被低估，P 值跟着变小，前面的 `1, 1, 1` 就是这么来的。

于是，就有了两种处理流程：

- **同一行来自同一次实验**：对照和处理带着同一份批次差异，每行除以自己的对照，正好把它约掉，再按行配对检验。这就是 `One experiment per row`。
- **每个样品彼此独立**：行与行之间没有配对关系，对照组内部的波动本身就是误差的一部分，予以保留，所以统一除以对照组的平均值，再做非配对检验。这就是 `Independent samples`。

#### Tips: 上样量这一步，XSTARS 也能帮你算好

1.8 还新加了一个 **BCA Protein Loading** 工具（Experiment Presets → More）。选中 BSA 标准品和样品的 OD 值，XSTARS 就会拟合标准曲线、反算每个样品的浓度，再直接给出一张上样表：每个样品取多少 µL，loading buffer 和稀释液各加多少，才能让每个样品的蛋白量都一样。上样量的差异在跑胶之前就先压了下来，剩下的再交给内参去校正。

<figure markdown="span">
[![BCA Protein Loading 窗口：标准曲线、所选 protocol 和上样设置](img/wb-bca.png)](img/wb-bca.png)
<figcaption>图 5. BCA Protein Loading 窗口。上面是拟合好的标准曲线，下面是上样设置；确认后再选样品的 OD 值。</figcaption>
</figure>

## XSTARS 如何处理这两个流程？

从 1.8 起，XSTARS 把上述的两种处理流程做成了预设里的**一个选项**，选完之后，换算和检验一次做完。

不过录入数据之前，最好还是按顺序确认以下三件事：

1. 同一份样品是不是上了不止一次？是的话，先取平均，算一个重复。
2. **每一行的对照和处理，是不是来自同一次实验？** 是，选 `One experiment per row`；不是，选 `Independent samples`。
3. 内参和目的蛋白是不是在不同的膜上？是的话，**各蛋白的行顺序要对齐**（建议图注写明内参来自哪张膜）。

第二个问题拿不准时，建议直接翻实验记录本看取材和处理批次，看看同一行的样品，是不是同一批细胞、同一次处理得来的。

## 三种常见的上样方式

### 1. 同一张膜上排了多组样品

如果是 **C C C T T T**，三个对照、三个处理来自六份彼此独立的样品，请选择 `Independent samples`，这也是 XSTARS 的默认选项。

如果错选了 `One experiment per row`，XSTARS 会把第一行的 C 和第一行的 T 配成一对，而它们之间本来没有关系。用一组测试数据试过，只调换三个 T 的录入顺序，P 值会在 0.003 到 0.061 之间变化。

当然这里也有例外：C1 和 T1 出自同一批细胞，C2 和 T2 出自另一批，只是最后排在了同一张膜上。这种配对关系是真实的，录入时按批次对齐到同一行，选择 `One experiment per row`。

另一种常见排法是同一个实验分组 **A B C D 连跑三遍**，每遍对应一次独立实验。这时每次实验占一行，选 `One experiment per row`。三次实验的整体信号强弱往往不一样，如果当成独立样本算，这部分批次差异会全部落进误差里，容易掩盖真实的药效差异。

<figure markdown="span">
[![同一张膜的两种排法：左边 C C C T T T 六份独立样品，右边 A B C D 连跑三遍，下面是各自的录入表格和该选的选项](img/wb-one-membrane.png)](img/wb-one-membrane.png)
<figcaption>图 6. 同一张膜上的两种排法和各自的录入方式。左：C 是对照，T 是处理。右：A 是对照，B、C、D 是三种处理。条带为示意。</figcaption>
</figure>

<figure markdown="span">
[![三张柱状图：a 按独立样本，三个比较都是 ns；b 每行除以自己的对照，对照组没有误差棒，三个比较都是两颗星；c 除以对照组平均值，对照组有误差棒，三个比较也都是两颗星](img/wb-abcd.png)](img/wb-abcd.png)
<figcaption>图 7. 同一组 A B C D 数据，三种设置。a：选 Independent samples，三个比较都不显著（P &gt; 0.05）。b、c：选 One experiment per row，三个比较都显著（P &lt; 0.01）。b 中每行除以自己的对照，对照都是 1，没有误差棒；c 中统一除以对照组的平均值，对照组也有误差棒。b 和 c 的 P 值完全一致；a 和 c 的柱子和误差棒完全相同，只有检验不同。</figcaption>
</figure>

[Lew [4]](https://pmc.ncbi.nlm.nih.gov/articles/PMC2042947) 讨论过同样的设计：每天做一遍对照和各处理，连做几天。他建议把每一遍当成一个区组来分析，不用普通的单因素方差分析，也不要先换算成对照的百分比再做方差分析。

### 2. 目的蛋白和内参来自同一张膜，按实验批次分膜重复

每张膜上是一次独立实验的一套样品，一张膜占一行，选 `One experiment per row`。每张膜各自除以本膜的对照，由此可以消除转膜和曝光带来的膜间差异。前提同样得是生物学重复；如果几张膜跑的是同一批裂解液，那就是技术重复，先取平均。

<figure markdown="span">
[![三张膜，每张膜上都有 A B C D 的目的蛋白和内参条带；表格里一张膜占一行，选 One experiment per row](img/wb-three-membranes.png)](img/wb-three-membranes.png)
<figcaption>图 8. 目的蛋白和内参同膜、分三张膜重复时的上样和录入。A 是对照，B、C、D 是三种处理。条带为示意。</figcaption>
</figure>

### 3. 目的蛋白较多，内参与目的蛋白不在同一张膜

有时候我们需要的目的蛋白太多，在一张膜里不能跑完，会设置“平行胶”进行实验，即分组、上样量、电泳和转膜条件都一样，让 M1 跑内参，M2 跑蛋白 A，M3 跑蛋白 B。

内参单放一张膜，不影响 **Replicates are** 的选择，判断逻辑还是一样的：膜上是 A B C D 三遍独立实验，选 `One experiment per row`；是 C C C T T T 六份独立样品，选 `Independent samples`。要留心的是表格里的**行顺序**必须一致，几个蛋白对齐后，软件才能把同一份样品的目的蛋白和内参配到一起。

<figure markdown="span">
[![三张平行胶 M1、M2、M3 的泳道排布，以及表格里每个蛋白的行顺序](img/wb-membranes.png)](img/wb-membranes.png)
<figcaption>图 9. 内参单独一张膜时的上样和录入。M1、M2、M3 是三张膜；A 是对照，B、C、D 是三种处理。</figcaption>
</figure>

#### Tips: 内参分膜时，图注要写清楚

由于 M1 的内参只能校正各孔实际上了多少蛋白，无法校正 M2 自己的转膜和曝光差异。建议写图注时要标明每个蛋白来自哪张膜，例如：

> Protein A (M2), protein B (M3) and GAPDH (M1) were detected on three membranes loaded with the same samples in one run; GAPDH from M1 is the loading control for both.

<figure markdown="span">
[![三种上样方式都归结为一个问题：同一行的对照和处理是否来自同一次实验；否选 Independent samples，是选 One experiment per row](img/wb-summary.png)](img/wb-summary.png)
<figcaption>图 10. 三种上样方式，一个问题，两种算法。每个色块是一个泳道。</figcaption>
</figure>

### 🌟 选错选项，P 值会差多少

下面是几组合成测试数据的对比，后三行里，三个数值依次是三个处理组相对对照的 P 值。

| 情况 | 正确选项 | 选对时的 P | 选错时的 P |
| --- | --- | --- | --- |
| C C C T T T，同一张膜 | Independent samples | 0.007 | 0.003 到 0.061，随行顺序变 |
| A B C D 三遍，同一张膜 | One experiment per row | 0.010 / 0.010 / 0.010 | 0.057 / 0.35 / 0.36 |
| 目的蛋白和内参同膜，三张膜 | One experiment per row | 0.009 / 0.009 / 0.009 | 0.41 / 0.84 / 0.64 |
| 内参在 M1，蛋白 A 在 M2 | One experiment per row | 0.010 / 0.014 / 0.014 | 0.065 / 0.46 / 0.42 |

两种算法算出来的 P 值常常隔着一个显著性阈值。我们建议选项只能跟着实验做法定，而不是两种都跑一遍、挑 P 值小的那个留着，那就变成按结果挑方法了。

需要注意的是，以上这些例子每组只有 3 次重复，用来演示两个选项的差别。有的期刊对样本量另有要求，比如 British Journal of Pharmacology 要求每组至少 5 个独立样本 [3]。

## XSTARS 具体怎么算

有内参时，两个选项的第一步相同：每个泳道先算目的蛋白 ÷ 内参。

**Independent samples**

1. 所有比值除以对照组的平均值。对照组均值为 1，也有误差棒。
2. 两组做非配对 t 检验；三组以上做单因素方差分析，和对照比较接 Dunnett，两两比较接 Tukey。

**One experiment per row**

1. 每行除以本行自己的对照，每次实验的对照都是 1。
2. 在比值的对数上按行配对检验。两组用比值配对 t 检验，也就是 Prism 的 ratio paired t test；三组以上做重复测量方差分析（Geisser-Greenhouse 校正），再用比值配对 t 检验逐一比较，Holm 校正。

取对数基于两个原因，一是幅度对称：条带翻倍和减半的变化幅度相同，比如在原始尺度上是 +1 和 −0.5，取对数后变成 +0.69 和 −0.69，正好对称。二是批次效应：实验之间的整体差异也是乘上去的（比如某次曝光让所有条带都亮了一倍），取对数后它变成一个相加的常数，按行配对正好减掉。Kreutz 等分析免疫印迹数据后也得出，误差主要是相乘的，服从对数正态分布，并建议先取对数 [5]。

如上文提到的，这里不能直接拿归一化出来的 1, 1, 1 和处理组做普通 t 检验。这三个 1 是除出来的常数，没有波动。把它们当成实测值，等于默认对照组零误差，自由度也多算了一倍，P 值容易偏小。

➡️ 想让对照组也有误差棒，把 `Divide each row by` 改成 `The mean of the controls`。这时误差棒里包含实验之间的差异，但 P 值不变，因为所有行除以的是同一个数。

<figure markdown="span">
[![两个选项的计算流程：先算目的蛋白除以内参，再除以对照组平均值或本行对照，最后做非配对检验或按行配对检验](img/wb-calc.png)](img/wb-calc.png)
<figcaption>图 11. 两个选项从灰度值到检验的计算流程。数字为举例。</figcaption>
</figure>

One experiment per row 的结果和 R、Prism 都核对过：[82 个与 R 一致，98 个与 Prism 一致](https://github.com/Frankkk1912/xstars/tree/main/validation/wbratio)。

### 写文章时，Methods 怎么写？

如果你想在文章中引用，可以参考下面的 Methods 说明：选了哪一项，就复制哪一段，再把方括号里的内容换成自己的。这两段按三组以上、都和对照比较来写；如果只有两组，把 ANOVA 那一句换成段落下面给出的句子。

**Independent samples**

> [Target] band intensities were normalized to [GAPDH] from the same sample and expressed as fold change relative to the mean of [Control]. Data are shown as mean ± SEM (n = [3] per group). Groups were compared with one-way ANOVA, followed by Dunnett’s multiple comparisons test comparing each group with [Control]. P ≤ 0.05 was considered statistically significant. Statistics and figures were produced with XSTARS [1.8.0] (https://github.com/Frankkk1912/xstars).

只有两组时：*The two groups were compared with an unpaired two-tailed Student’s t-test.*

**One experiment per row**

> [Target] band intensities were normalized to [GAPDH] from the same sample and expressed as fold change relative to [Control] in the same experiment. Data are shown as mean ± SEM (n = [3] experiments). Groups were compared with one-way repeated-measures ANOVA with the Geisser-Greenhouse correction, followed by Holm’s multiple comparisons test comparing each group with [Control]. Tests were run on log-transformed ratios, matched by experiment. P ≤ 0.05 was considered statistically significant. Statistics and figures were produced with XSTARS [1.8.0] (https://github.com/Frankkk1912/xstars).

只有两组时：*The two groups were compared with a two-tailed ratio paired t-test (a paired t-test on log-transformed ratios).*

如果 `Divide each row by` 选的是 `The mean of the controls`，请把第二段里的 “relative to [Control] in the same experiment” 改成 “relative to the mean of [Control]”。误差棒改成了 SD，或者换了别的检验，文字也要跟着改。

---

感谢你读到这里。

本文提到的这几种上样方式是我们用得最多的，但肯定无法覆盖所有情况。如果你的上样方式或处理流程不在里面（比如一组样品分散在几张膜上），欢迎在 [GitHub](https://github.com/Frankkk1912/xstars/issues) 上提个 issue 或者直接联系我。

## 参考文献

1. He M, Jin S, Wan H, Zhang C. BandQuant: a web application for western blot quantification. *Bioinformatics Advances*. 2026;6(1):vbag292. [doi:10.1093/bioadv/vbag292](https://doi.org/10.1093/bioadv/vbag292)
2. Kütt J, Margus G, Kask L, Rätsepso T, Soodla K, Bernasconi R, et al. Simple analysis of gel images with IOCBIO Gel. *BMC Biology*. 2023;21:225. [doi:10.1186/s12915-023-01734-8](https://doi.org/10.1186/s12915-023-01734-8)
3. Curtis MJ, Alexander S, Cirino G, Docherty JR, George CH, Giembycz MA, et al. Experimental design and analysis and their reporting II: updated and simplified guidance for authors and peer reviewers. *British Journal of Pharmacology*. 2018;175(7):987–993. [doi:10.1111/bph.14153](https://doi.org/10.1111/bph.14153)
4. Lew M. Good statistical practice in pharmacology: Problem 2. *British Journal of Pharmacology*. 2007;152(3):299–303. [doi:10.1038/sj.bjp.0707372](https://doi.org/10.1038/sj.bjp.0707372)
5. Kreutz C, Bartolome Rodriguez MM, Maiwald T, Seidl M, Blum HE, Mohr L, et al. An error model for protein quantification. *Bioinformatics*. 2007;23(20):2747–2753. [doi:10.1093/bioinformatics/btm397](https://doi.org/10.1093/bioinformatics/btm397)
