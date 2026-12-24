---
title: 'XSTARS v1.8: dose and time in one experiment, and too many groups to compare?'
description: 'XSTARS 1.8 adds grouped charts, two-way ANOVA and letter marks.'
---

# XSTARS v1.8: dose and time in one experiment, and too many groups to compare?

XSTARS 1.8 adds grouped charts, two-way ANOVA and letter marks.
{ .xs-sub }

Many experiments come with two factors built in: several doses at several time points, wild type and knockout with and without a drug, several tissues across several genotypes. Up to version 1.7, XSTARS gave you two ways to handle such data. You could split it by day into separate figures and run a one-way analysis on each. Or you could line up all nine groups and compare every pair, which left 36 brackets stacked higher than the bars themselves (Figure 1, left).

<figure markdown="span">
[![Left: nine groups in a row with 36 brackets stacked above the bars. Right: the same data as a grouped chart with letters](img/v18-lead-en.png)](img/v18-lead-en.png)
<figcaption>Figure 1. One synthetic data set (3 time points × 3 doses, 4 wells per cell). Left: nine groups, one-way ANOVA and all pairwise comparisons. Right: the grouped chart in XSTARS 1.8, with two-way ANOVA and letters.</figcaption>
</figure>

In mid-December a user asked whether XSTARS could draw grouped bar charts, and whether it could mark significance with letters such as a, b and ab, like a figure they had made in SPSS. The two requests belong together: once both factors go into one figure, the statistics have to become two-way as well.

So in 1.8 we added all three at once: grouped charts, two-way ANOVA and letters.

## Split by day, or all in a row: what does each one miss?

With all the groups in a row, the first problem is that you cannot read the figure. Nine groups make 36 pairs. Nobody is interested in most of them (Low on Day 1 against Control on Day 7, for example), yet they crowd the comparisons you do care about, taking up space and counting towards the correction for multiple comparisons.

Splitting by day is not wrong in itself, and XSTARS still offers it, as explained below. But it cannot answer what is often the most interesting question: **does the effect of the drug change over time?** Each day is analysed alone, with the other two days out of the room, so there is nothing to answer it with. In a two-way ANOVA, this is the interaction.

## 🌟 How does XSTARS v1.8 handle it?

The table is laid out like the labeled mode for Western blot and qPCR. One factor goes in the first column (rows with the same label are replicates) and the other factor takes the remaining columns. Select the table and tick `Grouped Chart` under `Run Analysis → Figure`. You get one grouped chart, with the two-way ANOVA done at the same time (Figure 2). To cluster by dose instead, tick `Swap rows and columns`.

<figure markdown="span">
[![Left: a table with Day in the first column and Control, Low and High in the others. Right: the grouped chart it becomes with Grouped Chart ticked](img/v18-layout-en.png)](img/v18-layout-en.png)
<figcaption>Figure 2. Each label in the first column becomes a cluster of bars (box and violin plots work too), and each of the other columns keeps its own color.</figcaption>
</figure>

The results include:

- The ANOVA table: F, P and partial η² for both factors and their interaction, with Type III sums of squares.
- Comparisons within each cluster, using the pooled error of the whole model, with each cluster as one family. All pairs use Tukey and comparisons with a control use Dunnett; Holm-Šídák and Bonferroni are also available.
- Comparisons between clusters (Tukey on the estimated marginal means), if you tick `Letters between clusters`.

## One two-way ANOVA, three answers

For the same data, a single two-way ANOVA answers three questions (Figure 3). Does time matter? Does the dose matter? Does the effect of the dose change over time?

<figure markdown="span">
[![Results for the three questions: Day F(2, 27) = 200.43, Group F(2, 27) = 315.96, interaction F(4, 27) = 42.40, all with P below 0.0001](img/v18-questions-en.png)](img/v18-questions-en.png)
<figcaption>Figure 3. Two-way ANOVA of the data in Figure 1 (Type III).</figcaption>
</figure>

The third question is the easiest to overlook, and only an analysis of both factors together can answer it. If the drug did about the same thing every day, the three lines would run roughly parallel and the interaction would not be significant. In this data set the lines spread further apart as the days go by (Figure 4). The interaction has P < 0.0001: Low and High do much more on Day 7 than on Day 1.

<figure markdown="span">
[![Left: parallel lines when there is no interaction. Right: in this data set the lines spread apart over the days](img/v18-interaction-en.png)](img/v18-interaction-en.png)
<figcaption>Figure 4. Left: what no interaction would look like (a sketch, not real data). Right: the cell means of the data in Figure 1.</figcaption>
</figure>

## How did we choose the defaults in XSTARS?

**Why Type III sums of squares?** Wells get contaminated and animals die partway through, so the cells of a real experiment often end up with different numbers of values. When the cells are equal in size, the types of sums of squares all give the same result. When they are not, only Type III agrees with Prism and SPSS, so XSTARS uses Type III throughout.

**Why is each cluster its own family of comparisons?** What we usually want to know is how the doses differ on the same day, not how Low on Day 1 differs from Control on Day 7. XSTARS therefore compares only the columns within a cluster and corrects each cluster separately, which is also Prism's default (one family per row). The error is the pooled error of the whole model, as in R's emmeans. A table with only two columns is the exception. Each cluster then holds a single comparison, and correcting it alone would correct nothing, so all the clusters form one family (Šídák by default). Prism treats such tables the same way.

**Why letters?** With many groups, brackets soon fill the whole figure (Figure 1, left). Letters pack the same information into one symbol: within a cluster, groups that share a letter do not differ significantly, and the group with the largest mean gets an a. The letters come straight from the same adjusted P values as the brackets, with no extra test, so switching to letters does not change any conclusion (Figure 5). They work in ordinary one-way figures too: choose `Letters` under `Annotation Format`.

<figure markdown="span">
[![The same grouped chart marked with nine brackets on the left and with letters on the right](img/v18-letters-en.png)](img/v18-letters-en.png)
<figcaption>Figure 5. One grouped chart, marked in two ways. Left: brackets for all pairs, three per cluster. Right: letters. On Day 1, Control and Low both carry a b, which matches the ns on the left.</figcaption>
</figure>

**How do you read the uppercase letters above the clusters?** They compare the estimated marginal means of the clusters, that is, each cluster averaged over its columns (A, B and C in Figure 1, right). They are off by default; tick `Letters between clusters` when you need them. When the interaction is significant, though, how far apart two clusters are depends on which column you look at, so conclusions from the averages are best read with care. XSTARS says so in the results as well.

**Why are Western blot and qPCR analysed cluster by cluster by default?** Labeled Western blot and qPCR tables can now go into one figure too, with one cluster per protein or gene. But each protein or gene is normalized on its own, which makes the clusters closer to separate experiments. Both presets therefore default to `Each cluster separately`, the usual one-way analysis within every cluster, instead of one two-way ANOVA. Whether each row of a Western blot is one experiment, and which test follows from that, has an article of its own: [Different blot layouts, different tests: how XSTARS gets Western blot statistics right](wb-replicates.md).

## 🤔 Does XSTARS get the numbers right?

As before, we compare every new test with R and GraphPad Prism, value by value, before we release it:

| What | Compared with | Values compared |
| --- | --- | --- |
| Two-way ANOVA | R (car, emmeans) | 765 |
| Two-way ANOVA | GraphPad Prism 11.2 | 624 |
| Letters | R (multcompView) | 312 |
| Western blot matched by experiment | R | 82 |
| Western blot matched by experiment | GraphPad Prism 11.2 | 98 |
| Total | | 1,881, all in agreement |

The two-way part uses eight data sets: balanced and unbalanced designs, an interaction that reverses direction, one with no effect at all, and whole numbers with ties. The data, scripts and outputs are in [validation/](https://github.com/Frankkk1912/xstars/tree/main/validation) in the repository, and you are welcome to run them yourself. The existing analyses have not changed: the same data and settings give exactly the same results in 1.8 as in 1.7.0.

## ➡️ What else is in 1.8?

- The Western blot preset has a new option, `Replicates are`, covered in the article linked above.
- BCA protein loading (`Experiment Presets → More`): enter the BSA standards and sample ODs, and get the µL of protein, loading buffer and diluent for every sample.
- `Protocols`: keep your lab's BCA settings in a small file that you can edit, import, export and share. It holds settings only, no data.
- Three new presets: LDH cytotoxicity, dual luciferase, and migration / invasion / colony formation (including wound closure).
- `Transform Data` (formerly Transform Only): turn a long table from an instrument or R into a wide one. A second factor becomes the first column, ready for a grouped chart.
- AI agents can call XSTARS directly (through pip for now; a later version will put it in the installers). After `pip install "xstars[mcp]"`, Claude, Cursor and others can use the tests and figures in XSTARS over MCP.

Full release notes and downloads are on [GitHub](https://github.com/Frankkk1912/xstars/releases/tag/v1.8.0).

## What it does not do yet

Two-way ANOVA currently covers unpaired, continuous data, with at least 2 values in every cell. Repeated measures, such as the same mouse measured at several time points, and three-factor designs are not supported yet. Post-hoc tests such as Duncan and LSD are not available yet either.

Thank you to the user who sent us the feedback. If you have a design that 1.8 still cannot draw, or a result that does not match other software, please [open an issue on GitHub](https://github.com/Frankkk1912/xstars/issues) or contact me directly. It helps to include how your table is laid out, so that we can check it against ours.
