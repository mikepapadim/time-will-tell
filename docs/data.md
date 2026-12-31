# The data

SUPPORT and METABRIC are two files (0.6 MB and 0.1 MB) from the repository of [DeepSurv](https://github.com/jaredleekatzman/DeepSurv), the same that
pycox uses. The demo downloads them into `~/.cache/time-will-tell`, and checks their SHA-256. They are not in this repository, because we found no clear licence for passing them on.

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

**GBSG.** From the repository of DeepSurv too (0.1 MB). We matched it with `gbsg` and `rotterdam` in the R package `survival`: 2,186 of the 2,232 people
could be matched by age, lymph nodes and both receptors, and for all of them the hormone therapy, the menopause and the size of the tumour agree. The 686
people of the German study are those with an event if the cancer came back or they died; the 1,546 from Rotterdam agree with that in 93 % of the cases.

**FLCHAIN.** A [study of the free light chains in the blood](https://vincentarelbundock.github.io/Rdatasets/doc/survival/flchain.html) of people over 50
in Olmsted County, Minnesota, from the R package `survival`, by way of Rdatasets (0.3 MB, a fixed commit). This file has names. As in pycox, only the
6,524 people whose creatinine was measured take part. Unlike in pycox, the networks do not see the year of the sample, nor the FLC group, which follows
from kappa and lambda. The study groups the causes of death by the chapters of ICD-9: the demo shows *Circulatory*, *Neoplasms* (cancer), and all others together.

SUPPORT recorded race, and the networks see it, as those of pycox do. The page has no control for it.
