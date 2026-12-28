"""Draw what changes when a task improves: the change of every rank over the midpoint interval of every task."""

from plot_parts import BLUE, CELL_HEIGHT, CELL_WIDTH, GRAY, TASKS, Sheet, check, heat_map, load

PRIMARY = load("midpoint_change")["primary"]
# Room under the cells for the scale, and above them for the two lines of column names.
FLOOR, HEAD = 22, 24
# Room for the names of the rows to the left of the cells. The figure stands beside its caption
# and is only as wide as the cells and these names.
NAMES, EDGE = 48, 3
HEIGHT = FLOOR + CELL_HEIGHT * len(TASKS) + HEAD
WIDE = CELL_WIDTH * len(TASKS)

check(PRIMARY["complete_runs"] == 24 and PRIMARY["lags"]["0"]["all"]["n"] == 120, "sample of the rank changes")

sheet = Sheet("midpoint", "Internal Scores when a Behavioral Score crosses its midpoint", HEIGHT, NAMES + WIDE + EDGE)
# Rows give the task whose score crosses its midpoint, columns the task whose rank is measured.
matrix = {row: {column: 100 * PRIMARY["matrix"][row][column] for column, _ in TASKS} for row, _ in TASKS}
heat_map(sheet, NAMES, FLOOR, matrix, (BLUE, GRAY), "Midpoint of", (5, 15, 30, 70))
sheet.text(NAMES + WIDE / 2, HEIGHT - 8.5, "Change in the rank of (% of its range)", 8.6, GRAY, align="center")
sheet.save()
