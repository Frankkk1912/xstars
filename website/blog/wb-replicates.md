---
title: 'Different blot layouts, different tests: how XSTARS gets Western blot statistics right'
description: 'If every control is 1, can you still run a t test? How XSTARS 1.8 handles Western blot statistics.'
---

# Different blot layouts, different tests: how XSTARS gets Western blot statistics right

If every control is 1, can you still run a t test? How XSTARS 1.8 handles Western blot statistics.
{ .xs-sub }

After running a Western blot and exporting a column of band intensities, I used to get stuck at the same point every time: which statistical test does this data actually need?

The easiest thing to do is to divide each experiment by its own control, so that every control becomes `1, 1, 1`, and then run an ordinary t test against the treated group. It looks as if the batch differences are gone. In fact it invites false positives. Those three `1`s are constants left over from a division: their variance is zero and the degrees of freedom are counted twice over, so the P value gets pushed down and a borderline difference is calculated into significance.

There is an opposite mistake as well. The experiments were matched by batch, but the data are analysed as independent samples. All the variation between batches goes into the error, and a real drug effect disappears underneath it.

So how you load your blot is more than a matter of personal habit. Each layout calls for its own statistical method, and the right and the wrong choice can be an order of magnitude apart.

<figure markdown="span">
[![The same three experiments analysed three ways: t test on 1, 1, 1 gives P = 0.0002, independent samples P = 0.06, matched by experiment P = 0.004](img/wb-lead-en.png)](img/wb-lead-en.png)
<figcaption>One synthetic data set (three experiments, control and treated) and the P values from three analyses.</figcaption>
</figure>

---

Now, with version 1.8, XSTARS starts helping you get this right. Open the Western blot preset and you will find a new option, `Replicates are`, with two choices: **Independent samples** and **One experiment per row**.

<figure markdown="span">
[![The Western blot preset in the XSTARS window, with Independent samples selected on the left and One experiment per row on the right](img/wb-dialog-en.png)](img/wb-dialog-en.png)
<figcaption>Figure 1. The Western blot preset in the XSTARS window. Choosing One experiment per row reveals Divide each row by.</figcaption>
</figure>

Unfortunately, XSTARS still cannot<del>, and never will,</del> make this choice for you. What reaches the table is only a set of numbers. Nothing in it shows whether two lanes came from the same sample (technical vs biological replicates), or which treatments were done separately. Only you know that.

> Update: if you quantify the bands in XLUMEN, it already records which membrane belongs to which experiment. When one membrane is one experiment, the current version tells you on export which option to choose in XSTARS. The other layouts follow in the next version.

Still, we have made the decision a great deal simpler. There is only one criterion: **do the control and the treatments in a row come from the same experiment?** If they do, choose `One experiment per row`. If not, choose `Independent samples`.

<figure markdown="span">
[![Flow chart: first ask whether any sample was loaded more than once, then whether the control and treatments in a row come from the same experiment](img/wb-flow-en.png)](img/wb-flow-en.png)
<figcaption>Figure 2. How to choose: deal with technical replicates first, then ask whether each row is one experiment.</figcaption>
</figure>

## Why does it work this way?

I compared the software most often used for Western blots. Most of it stops at band quantification and loading-control correction. The step that matters most, comparing the replicates, is still left for you to do elsewhere:

| Software | Loading-control correction | Statistics across replicates |
| --- | --- | --- |
| [ImageJ / Fiji](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | Not built in, do it yourself | Not built in |
| [Image Lab, iBright](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | Built in | Not in the standard workflow |
| [Empiria Studio](https://www.licorbio.com/empiria-studio) | Built in | Gives SD and %CV; the website mentions statistical analysis without naming the tests |
| [IOCBIO Gel](https://link.springer.com/article/10.1186/s12915-023-01734-8) | Corrects with a reference sample shared by all gels | Export and do it yourself; the authors used R |
| [BandQuant](https://academic.oup.com/bioinformaticsadvances/article/6/1/vbag292/8866639) | Built in | Group statistics; the paper does not say whether they are matched by experiment |
| [GraphPad Prism](https://www.graphpad.com/guides/prism/latest/statistics/stat_how_to_ratio_t_test.htm) | No Western blot preset, do it yourself | All the tests are there; you choose |

ImageJ, Image Lab, iBright and BandQuant follow the comparison table in the BandQuant paper [1], IOCBIO Gel follows its own paper [2], and the rest follow their websites or documentation.

Dedicated statistics software such as Prism does not even ask the question, because it has no Western blot preset. You correct for the loading control and divide by the control step by step, and you pick the test yourself. Prism does have the methods for matched experiments (the ratio paired t test for two groups; for three or more, repeated-measures ANOVA after you log-transform the ratios), but the practical problem is that you have to know to use them. If you do not, it is easy to end up running an ordinary t test of the normalized “1, 1, 1” against the treated group. That underestimates the error, makes the difference look more significant than it is, and gives a P value that is clearly too small (Figure 3). Journals explicitly reject this kind of false positive. The statistics guidelines of the British Journal of Pharmacology, for example, state that when normalization leaves the control without any error, the data must not go into parametric tests such as the t test or ANOVA [3].

<figure markdown="span">
[![The same data: an ordinary t test on 1, 1, 1 gives P = 0.0002, a ratio paired t test gives P = 0.004](img/wb-ones-en.png)](img/wb-ones-en.png)
<figcaption>Figure 3. Two tests on the same synthetic data. Only the control and Drug_A are compared, with no correction for multiple comparisons.</figcaption>
</figure>

### 🤔 What differences does one band contain?

The intensity of a band is never only the drug effect. Run the same samples on another day, or on another membrane, and the whole row of bands can turn brighter or darker together. Take the intensity apart and there are at least four things mixed in it:

- **True drug effect**: the only one we want to establish and compare.
- **Loading**: how much protein actually went into each well. The loading control can usually correct for it.
- **Batch effect**: cell condition, electrophoresis, transfer, antibody incubation and exposure time tend to make all the bands of one experiment brighter or darker together.
- **Random error**: variation between samples, plus uneven pipetting and transfer. It cannot be removed. You can only estimate it from replicates and leave the test to judge (is the P value significant?).

<figure markdown="span">
[![The bands seen on the membrane equal the product of true drug effect, loading, batch effect and random error, each drawn as its own strip](img/wb-parts-en.png)](img/wb-parts-en.png)
<figcaption>Figure 4. The four things mixed into the intensity of one band, and what to do about each. Bands are schematic.</figcaption>
</figure>

A BCA assay for total protein and the intensity of the loading control take care of the second item. The real trouble is how to remove the systematic differences between batches. Get this wrong and either the batch effect is counted as error and buries the drug effect, or the error is underestimated and the P value shrinks with it. That is where the `1, 1, 1` above comes from.

Hence two ways to process the data:

- **Each row comes from one experiment**: the control and the treatments carry the same batch effect, so dividing each row by its own control cancels it, and the tests are matched by row. This is `One experiment per row`.
- **Every sample is independent**: the rows are not matched, and the variation inside the control group is part of the error and has to stay. Everything is divided by the mean of the controls and the tests are unpaired. This is `Independent samples`.

#### Tips: XSTARS can work out the loading for you too

Version 1.8 also adds a **BCA Protein Loading** tool (Experiment Presets → More). Select the OD values of the BSA standards and of your samples, and XSTARS fits the standard curve, calculates the concentration of each sample and hands you a loading table: how many µL of each sample, loading buffer and diluent to mix so that every sample carries the same amount of protein. Differences in loading are reduced before the gel is even run, and the loading control corrects what remains.

<figure markdown="span">
[![The BCA Protein Loading window: standard curve, selected protocol and loading settings](img/wb-bca.png)](img/wb-bca.png)
<figcaption>Figure 5. The BCA Protein Loading window, with the fitted standard curve on top and the loading settings below. After you confirm, select the OD values of the samples.</figcaption>
</figure>

## How does XSTARS handle the two?

From 1.8, XSTARS turns these two procedures into **one option** in the preset. Once you have chosen, the conversion and the tests are done in one go.

Before you enter the data, though, it is best to check three things in order:

1. Was any sample loaded more than once? If so, average those lanes first and count them as one replicate.
2. **Do the control and the treatments in each row come from the same experiment?** If they do, choose `One experiment per row`. If not, choose `Independent samples`.
3. Are the loading control and the target on different membranes? If so, **keep the rows of every protein in the same order** (and say in the figure legend which membrane the loading control came from).

If you are unsure about the second one, go straight to your lab notebook and look up the sampling and treatment batches: did the samples in a row come from the same batch of cells and the same treatment?

## Three common layouts

### 1. Several groups of samples on one membrane

With **C C C T T T**, where three controls and three treated samples are six independent samples, choose `Independent samples`. This is also the default in XSTARS.

If you choose `One experiment per row` by mistake, XSTARS pairs the C and the T of the first row, although nothing connects them. In one test data set, changing only the order in which the three T values were entered moved the P value between 0.003 and 0.061.

There is an exception, of course. C1 and T1 may come from one batch of cells and C2 and T2 from another, and only end up on the same membrane. That match is real: put each batch in its own row and choose `One experiment per row`.

The other common layout is the same set of groups, **A B C D, run three times in a row**, each pass an independent experiment. Each experiment then takes one row: choose `One experiment per row`. The overall signal usually differs between the three experiments. Analysed as independent samples, all of that batch effect falls into the error and can easily hide the real drug effect.

<figure markdown="span">
[![Two layouts on one membrane: C C C T T T as six independent samples, and A B C D run three times, each with its table and the option to choose](img/wb-one-membrane-en.png)](img/wb-one-membrane-en.png)
<figcaption>Figure 6. Two layouts on one membrane and how to enter each. Left: C is the control and T the treatment. Right: A is the control; B, C and D are three treatments. Bands are schematic.</figcaption>
</figure>

<figure markdown="span">
[![Three bar charts: a, independent samples, all ns; b, each row divided by its own control, no error bar on the control, all two stars; c, divided by the mean of the controls, error bar on the control, all two stars](img/wb-abcd.png)](img/wb-abcd.png)
<figcaption>Figure 7. The same A B C D data under three settings. a: Independent samples, none of the three comparisons is significant (P &gt; 0.05). b, c: One experiment per row, all three are significant (P &lt; 0.01). In b, each row is divided by its own control, so every control is 1 and has no error bar; in c, every row is divided by the mean of the controls, so the control has an error bar too. The P values in b and c are exactly the same. The bars and error bars in a and c are identical; only the test differs.</figcaption>
</figure>

[Lew](https://pmc.ncbi.nlm.nih.gov/articles/PMC2042947) [4] discusses the same design: the control and every treatment once a day, repeated over several days. He recommends treating each round as a block, instead of using an ordinary one-way ANOVA or converting to a percentage of the control before the ANOVA.

### 2. Target and loading control on one membrane, one membrane per experiment

Each membrane carries the samples of one independent experiment and takes one row: choose `One experiment per row`. Each membrane is divided by its own control, which removes the differences in transfer and exposure between membranes. Again, these have to be biological replicates. If the membranes all carry the same lysates, they are technical replicates: average them first.

<figure markdown="span">
[![Three membranes, each with target and loading control bands for A B C D; one membrane per row in the table](img/wb-three-membranes-en.png)](img/wb-three-membranes-en.png)
<figcaption>Figure 8. Loading and data entry when target and loading control share a membrane and the experiment is repeated on three membranes. A is the control; B, C and D are three treatments. Bands are schematic.</figcaption>
</figure>

### 3. Many targets, with the loading control on another membrane

Sometimes there are too many targets for one membrane, so we run parallel gels: the same groups, loading, electrophoresis and transfer, with M1 probed for the loading control, M2 for protein A and M3 for protein B.

Giving the loading control its own membrane does not affect **Replicates are**. The logic is the same: if the membrane holds three independent passes of A B C D, choose `One experiment per row`; if it holds the six independent samples C C C T T T, choose `Independent samples`. What needs care is the **row order** in the table. It must be the same for every protein, so that the software can match the target and the loading control of the same sample.

<figure markdown="span">
[![Lane layout of the parallel gels M1, M2 and M3, and the row order of each protein in the table](img/wb-membranes-en.png)](img/wb-membranes-en.png)
<figcaption>Figure 9. Loading and data entry when the loading control has its own membrane. M1, M2 and M3 are three membranes; A is the control; B, C and D are three treatments.</figcaption>
</figure>

#### Tips: say so in the legend when the loading control is on another membrane

The loading control on M1 can only correct for how much protein went into each well. It cannot correct for the transfer and exposure of M2. So it is a good idea to state in the legend which membrane each protein came from, for example:

> Protein A (M2), protein B (M3) and GAPDH (M1) were detected on three membranes loaded with the same samples in one run; GAPDH from M1 is the loading control for both.

<figure markdown="span">
[![Three layouts lead to one question, whether the control and treatments in a row come from the same experiment: No means Independent samples, Yes means One experiment per row](img/wb-summary-en.png)](img/wb-summary-en.png)
<figcaption>Figure 10. Three layouts, one question, two calculations. Each coloured block is a lane.</figcaption>
</figure>

### 🌟 How far off is the P value with the wrong option?

The table compares several synthetic test data sets. In the last three rows, the three values are the P values of the three treatments against the control.

| Layout | Right option | P with the right option | P with the wrong option |
| --- | --- | --- | --- |
| C C C T T T, one membrane | Independent samples | 0.007 | 0.003 to 0.061, depending on row order |
| A B C D three times, one membrane | One experiment per row | 0.010 / 0.010 / 0.010 | 0.057 / 0.35 / 0.36 |
| Target and loading control together, three membranes | One experiment per row | 0.009 / 0.009 / 0.009 | 0.41 / 0.84 / 0.64 |
| Loading control on M1, protein A on M2 | One experiment per row | 0.010 / 0.014 / 0.014 | 0.065 / 0.46 / 0.42 |

The P values from the two calculations often sit on opposite sides of the significance threshold. Let the way the experiment was done decide the option. Running both and keeping the smaller P value is choosing the method by its result.

Note that these examples have only 3 replicates per group, to show the difference between the two options. Some journals ask for more: the British Journal of Pharmacology, for example, requires at least 5 independent samples per group [3].

## What exactly does XSTARS calculate?

With a loading control, both options start with the same step: target ÷ loading control, lane by lane.

**Independent samples**

1. Every ratio is divided by the mean of the controls. The control group has a mean of 1 and its own error bar.
2. Two groups get an unpaired t test. Three or more get one-way ANOVA, followed by Dunnett against the control or Tukey for all pairs.

**One experiment per row**

1. Each row is divided by its own control, so the control is 1 in every experiment.
2. The tests run on the logarithm of the ratios, matched by row. Two groups get the ratio paired t test, the same test as in Prism. Three or more get repeated-measures ANOVA with the Geisser-Greenhouse correction, followed by ratio paired t tests with Holm’s correction.

There are two reasons for the logarithm. The first is symmetry: a band that doubles and a band that halves have changed by the same factor, but on the original scale that is +1 and −0.5. After taking logs it is +0.69 and −0.69, which is symmetric. The second is the batch effect: overall differences between experiments multiply too (an exposure that makes every band twice as bright, for example). After taking logs that becomes an added constant, and matching by row subtracts it. Kreutz et al. also concluded from immunoblotting data that the error is mainly multiplicative and log-normally distributed, and recommend taking logs first [5].

As mentioned above, the normalized 1, 1, 1 cannot go straight into an ordinary t test against the treated group. Those three 1s are constants from a division and do not vary. Treating them as measurements assumes a control group without error and doubles the degrees of freedom, so the P value tends to be too small.

➡️ To give the control group an error bar, set `Divide each row by` to `The mean of the controls`. The error bars then include the differences between experiments, but the P values stay the same, because every row is divided by the same number.

<figure markdown="span">
[![How the two options calculate: target divided by loading control, then divided by the mean of the controls or by the row's own control, then unpaired or matched tests](img/wb-calc-en.png)](img/wb-calc-en.png)
<figcaption>Figure 11. From band intensity to test under each option. The numbers are examples.</figcaption>
</figure>

The results of One experiment per row have been checked against R and Prism: [82 agree with R and 98 with Prism](https://github.com/Frankkk1912/xstars/tree/main/validation/wbratio).

### Methods text for your paper

Copy the paragraph for the option you chose and replace the parts in [brackets]. The wording is for three or more groups compared with a control; for two groups, replace the sentence about ANOVA with the one below each paragraph.

**Independent samples**

> [Target] band intensities were normalized to [GAPDH] from the same sample and expressed as fold change relative to the mean of [Control]. Data are shown as mean ± SEM (n = [3] per group). Groups were compared with one-way ANOVA, followed by Dunnett’s multiple comparisons test comparing each group with [Control]. P ≤ 0.05 was considered statistically significant. Statistics and figures were produced with XSTARS [1.8.0] (https://github.com/Frankkk1912/xstars).

Two groups: *The two groups were compared with an unpaired two-tailed Student’s t-test.*

**One experiment per row**

> [Target] band intensities were normalized to [GAPDH] from the same sample and expressed as fold change relative to [Control] in the same experiment. Data are shown as mean ± SEM (n = [3] experiments). Groups were compared with one-way repeated-measures ANOVA with the Geisser-Greenhouse correction, followed by Holm’s multiple comparisons test comparing each group with [Control]. Tests were run on log-transformed ratios, matched by experiment. P ≤ 0.05 was considered statistically significant. Statistics and figures were produced with XSTARS [1.8.0] (https://github.com/Frankkk1912/xstars).

Two groups: *The two groups were compared with a two-tailed ratio paired t-test (a paired t-test on log-transformed ratios).*

If Divide each row by is set to The mean of the controls, write “relative to the mean of [Control]”. If you changed the error bars to SD or chose another test, change the text to match.

---

Thank you for reading this far.

The layouts in this post are the ones we use most, and they certainly do not cover everything. If your layout or workflow is not here (one set of samples spread over several membranes, for example), you are welcome to open an issue on [GitHub](https://github.com/Frankkk1912/xstars/issues) or contact me directly.

## References

1. He M, Jin S, Wan H, Zhang C. BandQuant: a web application for western blot quantification. *Bioinformatics Advances*. 2026;6(1):vbag292. [doi:10.1093/bioadv/vbag292](https://doi.org/10.1093/bioadv/vbag292)
2. Kütt J, Margus G, Kask L, Rätsepso T, Soodla K, Bernasconi R, et al. Simple analysis of gel images with IOCBIO Gel. *BMC Biology*. 2023;21:225. [doi:10.1186/s12915-023-01734-8](https://doi.org/10.1186/s12915-023-01734-8)
3. Curtis MJ, Alexander S, Cirino G, Docherty JR, George CH, Giembycz MA, et al. Experimental design and analysis and their reporting II: updated and simplified guidance for authors and peer reviewers. *British Journal of Pharmacology*. 2018;175(7):987–993. [doi:10.1111/bph.14153](https://doi.org/10.1111/bph.14153)
4. Lew M. Good statistical practice in pharmacology: Problem 2. *British Journal of Pharmacology*. 2007;152(3):299–303. [doi:10.1038/sj.bjp.0707372](https://doi.org/10.1038/sj.bjp.0707372)
5. Kreutz C, Bartolome Rodriguez MM, Maiwald T, Seidl M, Blum HE, Mohr L, et al. An error model for protein quantification. *Bioinformatics*. 2007;23(20):2747–2753. [doi:10.1093/bioinformatics/btm397](https://doi.org/10.1093/bioinformatics/btm397)
