# The data

The demo downloads two files (0.6 MB and 0.1 MB) from the repository of [DeepSurv](https://github.com/jaredleekatzman/DeepSurv), the same that
pycox uses, into `~/.cache/time-will-tell`, and checks their SHA-256. They are not in this repository, because we found no clear licence for passing them on.

The columns in the files have no names, only numbers.

**SUPPORT.** We matched them with the [original data at UCI](https://archive.ics.uci.edu/dataset/880/support2). Of the 8,873 people, 5,687 have an age
that nobody else has. For these people, each of the eleven numbers and yes-or-no columns, the time and the outcome agree in every row, and the three
others agree in every row once their numbers are read like this:

| Column | Numbers |
|---|---|
| sex | 0 male, 1 female |
| race | 0 other, 1 white, 2 black, 3 hispanic, 4 asian, 5 not known |
| cancer | 0 metastatic, 1 no, 2 yes |

Some zeros stand for missing values, such as a blood pressure of 0. They stay as they are, as in pycox.

**METABRIC.** The names are those of the DeepSurv paper: MKI67, EGFR, PGR, ERBB2, hormone therapy, radiotherapy, chemotherapy, ER positive, age. We did
not check them against the original data.

The study recorded race, and the networks see it, as those of pycox do. The page has no control for it.
