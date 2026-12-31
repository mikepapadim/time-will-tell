# Time Will Tell

Nine neural networks learn from 8,873 patients who lives how long, and you watch them sort it out. Then pick a patient, change the age or the blood pressure, and the curve of their chances bends under your hand.

It is all Java, in one process. The networks are trained by [jitNN](https://github.com/beestream-ai/jitNN), [TornadoVM](https://github.com/beehive-lab/TornadoVM) compiles the kernels for the GPU while the program runs, and a [Quarkus](https://quarkus.io) server puts it on a page. The methods are those of [pycox](https://github.com/havakv/pycox) by Håvard Kvamme, written anew in Java and compared with it.

![Patients appear over time as glowing dots, sort themselves while nine networks learn, and the curves of one patient bend with the age](media/film.gif)

[The film](media/film.mp4) (36 seconds, no sound) is drawn from the data of a real session, not at live speed. [The page itself](media/time-will-tell.mp4), at real speed:

![The page: dots sort themselves while nine networks learn; then sliders bend the curves of one patient](media/time-will-tell.gif)

**Not medical advice.** These are old studies and small networks that are often wrong. They say nothing about you or anybody you know.

## Run it

With [JBang](https://www.jbang.dev), without cloning anything:

```bash
jbang tell@mikepapadim
```

Then open http://localhost:8108. You need Linux x86-64, an NVIDIA GPU with its driver, and the CUDA toolkit. TornadoVM comes from Maven Central; there is no SDK to install. The first start downloads the data of a study, 0.6 MB; the three others come when you choose them.

**Mac:** the Metal driver for Apple silicon is included, but nobody has run this demo on a Mac yet. [MAC_TESTING.md](MAC_TESTING.md) lists what is left to test.

`PORT` changes the port. The server listens on localhost only.

### Start faster with Leyden

In a clone, with JDK 25 or newer, `./run.sh` builds the demo and records an [AOT cache](https://openjdk.org/jeps/514) the first time. `./run.sh --plain` starts without it.

| Median of 5 starts, RTX 3070, JDK 25.0.1 | Without | With |
|---|---:|---:|
| The page answers | 0.35 s | 0.16 s |
| All nine networks are on the GPU | 4.0 s | 3.6 s |

## Try

1. **Watch the dots.** Left to right is how long somebody lived, bottom to top is how long the chosen network expects. At first it has no idea.
2. **Choose another method** below. All nine see the same people and have the same small network. Only the question is different.
3. **Click a dot**, then move the sliders.
4. **Choose A blood test:** 6,524 people over 50, and up to 14 years. Age says a lot there, so the networks are right about 80 % of pairs, and the dots sort themselves well. **Breast cancer** has 1,904 patients and up to 30 years. **Will it come back?** has 2,232 after an operation, and there the cancer coming back counts as much as death.
5. **Ask what from.** Of the people with the blood test, the study knows what they died from. A tenth network, DeepHit with several causes, learns that too: choose *What from* above the curve, and move the age.
6. **Ask how wrong they are.** *How wrong* draws the error of each network at each time, and a dashed line for somebody who says the same of everybody. A network above that line is worse than knowing nothing of the person.
7. **Show the code.** Each method is a few lines.

## Why not just predict a number?

Because of the blue dots. They were alive when the study last saw them, and nobody knows how long they lived. Leave them out, and the networks learn that people die sooner than they do. Take their last day for the end, and it is wrong too. Each of the nine methods has its own way to learn from "at least this long". The same question comes up for machines that have not failed yet, and for customers who have not left yet.

## How good are they?

Of two patients whom a network has not seen, how often does it know who dies first? Guessing gives 50 %. Here is the same for pycox, on the same patients:

| | SUPPORT: pycox | Java | METABRIC: pycox | Java | FLCHAIN: pycox | Java | GBSG: pycox | Java |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cox (`CoxPH`) | 61.3 % | 61.4 % | 63.8 % | 63.8 % | 80.5 % | 80.5 % | 67.6 % | 67.5 % |
| Cox, case and control (`CoxCC`) | 61.1 % | 61.2 % | 63.8 % | 63.7 % | 80.4 % | 80.5 % | 67.7 % | 67.5 % |
| Cox with time (`CoxTime`) | 61.7 % | 61.7 % | 66.2 % | 66.1 % | 80.4 % | 80.4 % | 68.1 % | 67.8 % |
| Logistic hazard (`LogisticHazard`) | 62.8 % | 62.7 % | 65.5 % | 65.2 % | 80.1 % | 80.1 % | 67.4 % | 67.5 % |
| Constant pieces (`PCHazard`) | 62.9 % | 62.8 % | 65.5 % | 65.0 % | 79.7 % | 79.7 % | 67.3 % | 67.3 % |
| Chances (`PMF`) | 62.9 % | 62.8 % | 65.6 % | 65.3 % | 80.0 % | 80.0 % | 67.3 % | 67.5 % |
| Many regressions (`MTLR`) | 62.1 % | 62.1 % | 65.3 % | 65.4 % | 79.4 % | 79.6 % | 67.1 % | 67.0 % |
| DeepHit (`DeepHitSingle`) | 63.4 % | 63.6 % | 66.6 % | 66.5 % | 80.3 % | 80.3 % | 66.9 % | 66.6 % |
| Yes or no (`BCESurv`) | 62.5 % | 62.4 % | 65.2 % | 65.5 % | 79.7 % | 79.8 % | 67.2 % | 67.3 % |

This is the time-dependent concordance, the mean of 25 trainings: five splits of the patients, and five networks for each. No method is more than 0.5 points away from pycox. The networks learn 10 times from everybody for SUPPORT, and 20 times for the others; nobody tuned them. All were trained on the GPU here, but METABRIC with jitNN on the CPU. With only five trainings, the means of the two libraries were up to 1.2 points apart, which is chance.

**What from?** For DeepHit with several causes (`DeepHit`) on FLCHAIN, also the means of 25 trainings, on the GPU, with 10 looks at everybody:

| Who dies of it first? | pycox | Java |
|---|---:|---:|
| Heart and circulation | 83.7 % | 83.8 % |
| Cancer | 69.1 % | 69.1 % |
| Something else | 83.5 % | 83.5 % |

**Do not trust the right edge of the curves.** Hardly anybody was followed for so long, and methods that cut time into pieces often let the last ones drop there. pycox does the same.

**Is it faster than pycox? That is not the point.** Networks this small train in a fraction of a second on a CPU too. The page needs some seconds because it scores all nine again after every four steps.

## How it works

- [`Losses`](src/main/java/demo/tell/survival/Losses.java): what the nine learn from, with the operators of jitNN. It finds the gradients by itself.
- [`Method`](src/main/java/demo/tell/survival/Method.java): batches, steps and curves. *Cox with time* asks its network for every patient at every time, 262,144 answers at once.
- [`Scores`](src/main/java/demo/tell/survival/Scores.java): two kernels of our own. One compares each patient with all others, 3 million pairs for SUPPORT. The other computes the Brier score and the log-likelihood at 101 times. They are operators of jitNN (`CustomOp`), so one engine owns the memory of the GPU.
- [`Causes`](src/main/java/demo/tell/survival/Causes.java): the tenth network, with a chance for each cause in each piece of time.
- [`Labels`](src/main/java/demo/tell/survival/Labels.java): cuts time into 25 pieces with about as many deaths in each.
- [`Race`](src/main/java/demo/tell/Race.java): the one thread that owns the GPU. The nine take turns.

Not here, but in pycox: the scores for administrative censoring, which need to know when each person would have left the study, simulated studies, the NWTCO study, and the KKBox data, which needs an account at Kaggle.

## Tests

`./mvnw package` runs them, on the GPU if there is one. They compare each loss, its gradients, the curves, the way time is cut, and the scores with numbers from pycox 0.3.0 (within 0.01 % of the largest), and check that each method learns. [`reference`](reference) has the Python scripts, and [`Compare`](src/test/java/demo/tell/survival/Compare.java) makes the first table above, [`CompareCauses`](src/test/java/demo/tell/survival/CompareCauses.java) the second.

## License and data

The code is under the [Apache License 2.0](LICENSE). pycox is under the BSD 2-Clause License, see [NOTICE](NOTICE). The data comes from the repositories of [DeepSurv](https://github.com/jaredleekatzman/DeepSurv) and [Rdatasets](https://github.com/vincentarelbundock/Rdatasets), and is not part of this one: [what is in it](docs/data.md).
