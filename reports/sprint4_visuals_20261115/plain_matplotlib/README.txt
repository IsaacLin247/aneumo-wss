PLAIN MATPLOTLIB GRAPHS

Six result graphs redrawn with the default Matplotlib style, standard fonts,
one bar color, ordinary linear axes, short titles, and labeled error bars.
The experimental results and Word document text are unchanged.

01: Model comparison, selected-checkpoint mean ± SD over 3 seeds.
02: Diversity pilot, final-checkpoint mean ± SD over 3 subset draws.
03: Largest prediction change over 12 anchor-order trials per condition.
04: Learning-rate attribution, selected-checkpoint mean ± SD over 3 seeds.
05: Largest prediction change over 36 mesh-row trials per condition.
06: Normalization, selected-checkpoint mean ± SD over 3 matched seeds.

The stability graphs summarize the largest observed change on a linear axis;
the small corrected values are printed explicitly. They are not accuracy scores.
SD is variability across the stated repeats, not a confidence interval.
CSV files retain all per-repeat values from the original experiment records.
PNG files can be pasted into Word or attached to cards. SVG files are vector copies.

Rebuild from the project root:
.venv/bin/python reports/sprint4_visuals_20261115/simplify_graphs.py
