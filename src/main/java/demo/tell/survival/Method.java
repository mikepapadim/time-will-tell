package demo.tell.survival;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.SplittableRandom;

import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.optim.Adam;

/** One of the nine, with its network. Learns from the training people of a study and draws curves for anybody. */
public final class Method implements AutoCloseable {

    public enum Kind {
        COX_PH("Cox", "how much more danger than others, at all times"),
        COX_CC("Cox, case and control", "the same, from pairs of people"),
        COX_TIME("Cox with time", "the danger may change with time"),
        LOGISTIC_HAZARD("Logistic hazard", "for each piece of time: does it happen now?"),
        PC_HAZARD("Constant pieces", "a constant danger in each piece of time"),
        PMF("Chances", "one chance for each piece of time"),
        MTLR("Many regressions", "chances that add up over time"),
        DEEP_HIT("DeepHit", "chances, and who comes first"),
        BCE_SURV("Yes or no", "for each piece of time: still alive?");

        public final String title;
        public final String idea;

        Kind(String title, String idea) {
            this.title = title;
            this.idea = idea;
        }

        boolean cox() {
            return this == COX_PH || this == COX_CC || this == COX_TIME;
        }
    }

    private static final int BATCH = 256;
    private static final int PIECES = 25;
    /** Times between two cuts, on a straight line, as interpolate(10) of pycox. */
    private static final int FINE = 10;
    /** Rows that Cox with time asks its network at once: the times by the people. */
    private static final int ROWS = 1 << 18;

    public final Kind kind;
    private final Study study;
    private final Network network;
    private final Adam optimizer;
    private final SplittableRandom random;
    private final float[] x;
    private final float[] t;
    private final int[] e;
    private final Labels labels;
    /** For Cox: people from the shortest time to the longest, and the people with an event. */
    private final int[] order;
    private final int[] died;
    /** For Cox with time, whose network wants small numbers. */
    private final double meanTime;
    private final double deviationTime;
    /** For each number of times that was asked for. */
    private final Map<Integer, Baseline> baselines = new HashMap<>();
    private int[] all = {};
    private int next;

    /** The danger of somebody for whom the network says 0. */
    private record Baseline(double[] times, double[] danger) {

        Baseline atMost(int most) {
            if (times.length <= most) {
                return this;
            }
            var fewer = new double[most];
            var together = new double[most];
            for (int r = 0; r < times.length; r++) {
                int to = (int) ((long) r * most / times.length);
                fewer[to] = times[r];
                together[to] += danger[r];
            }
            return new Baseline(fewer, together);
        }
    }

    public Method(Kind kind, Study study, long seed) {
        this.kind = kind;
        this.study = study;
        random = new SplittableRandom(seed);
        x = study.features(study.train);
        t = study.times(study.train);
        e = study.events(study.train);
        labels = kind.cox() ? null : Labels.quantiles(t, e, kind == Kind.PC_HAZARD ? PIECES + 1 : PIECES);
        order = Arrays.stream(Scores.order(t)).mapToInt(Integer::intValue).toArray();
        died = Arrays.stream(order).filter(i -> e[i] == 1).toArray();
        double sum = 0;
        for (float time : t) {
            sum += time;
        }
        meanTime = sum / t.length;
        double squares = 0;
        for (float time : t) {
            squares += (time - meanTime) * (time - meanTime);
        }
        deviationTime = Math.sqrt(squares / t.length);
        network = new Network(study.width + (kind == Kind.COX_TIME ? 1 : 0), outputs(), !kind.cox(), 10 * seed + 1);
        optimizer = new Adam(network.parameters(), 0.01f);
    }

    private int outputs() {
        return kind.cox() ? 1 : kind == Kind.PC_HAZARD ? labels.cuts.length - 1 : labels.cuts.length;
    }

    /** Looks once at everybody, 256 at a time. @return the mean loss */
    public double learn() {
        return learn(Integer.MAX_VALUE);
    }

    /** Goes on where it stopped, for at most this many batches, but not beyond the last person. @return the mean loss */
    public double learn(int batches) {
        baselines.clear();
        boolean pairs = kind == Kind.COX_CC || kind == Kind.COX_TIME;
        if (next == all.length) {
            all = pairs ? died.clone() : identity(t.length);
            next = 0;
            for (int i = all.length - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int swap = all[i];
                all[i] = all[j];
                all[j] = swap;
            }
        }
        double sum = 0;
        int begin = next;
        for (int b = 0; b < batches && next < all.length; b++) {
            int[] batch = Arrays.copyOfRange(all, next, Math.min(all.length, next + BATCH));
            Tensor loss = pairs ? pairs(batch) : kind == Kind.COX_PH ? cox(batch) : pieces(batch);
            loss.backward();
            optimizer.step();
            sum += loss.item() * batch.length; // now it all runs, as one GPU plan
            optimizer.zeroGrad();
            next += batch.length;
        }
        return sum / (next - begin);
    }

    /** The same. @return how many batches it was */
    public int learnSome(int batches) {
        if (next == all.length) {
            learn(1);
            return 1;
        }
        int left = Math.min(batches, Math.ceilDiv(all.length - next, BATCH));
        learn(left);
        return left;
    }

    /** The share of people that it has looked at this time. */
    public double seen() {
        return next / (double) all.length;
    }

    /** True after everybody was looked at, and before it starts again. */
    public boolean atEnd() {
        return next == all.length;
    }

    private static int[] identity(int n) {
        var all = new int[n];
        Arrays.setAll(all, i -> i);
        return all;
    }

    private Tensor people(int[] batch) {
        var rows = new float[batch.length * study.width];
        for (int i = 0; i < batch.length; i++) {
            System.arraycopy(x, batch[i] * study.width, rows, i * study.width, study.width);
        }
        return Tensor.of(rows, batch.length, study.width);
    }

    private Tensor pieces(int[] batch) {
        var times = new float[batch.length];
        var events = new int[batch.length];
        for (int i = 0; i < batch.length; i++) {
            times[i] = t[batch[i]];
            events[i] = e[batch[i]];
        }
        return loss(kind, network.forward(people(batch)), Targets.of(kind, labels, times, events, outputs()));
    }

    /** The loss for the kinds with pieces of time. */
    static Tensor loss(Kind kind, Tensor said, Targets targets) {
        int n = targets.people;
        int m = targets.pieces;
        return switch (kind) {
            case LOGISTIC_HAZARD -> Losses.logisticHazard(said, Tensor.of(targets.a, n, m), Tensor.of(targets.b, n, m));
            case BCE_SURV -> Losses.bceSurv(said, Tensor.of(targets.a, n, m), Tensor.of(targets.b, n, m));
            case PC_HAZARD -> Losses.pcHazard(said, Tensor.of(targets.a, n, m), Tensor.of(targets.b, n, m));
            case PMF -> Losses.pmf(said, Tensor.of(targets.a, n, m + 1), Tensor.of(targets.b, n, 1));
            case MTLR -> Losses.mtlr(said, Tensor.of(targets.a, n, m + 1), Tensor.of(targets.b, n, 1), Tensor.of(targets.c, m, m));
            case DEEP_HIT -> Losses.deepHit(said, Tensor.of(targets.a, n, m + 1), Tensor.of(targets.b, n, 1), Tensor.of(targets.c, n, n));
            default -> throw new IllegalArgumentException(kind + " has no pieces");
        };
    }

    private Tensor cox(int[] batch) {
        int[] sorted = Arrays.stream(batch).boxed().sorted((a, b) -> Float.compare(t[b], t[a])).mapToInt(Integer::intValue).toArray();
        return Losses.coxPh(network.forward(people(sorted)), Tensor.of(share(Arrays.stream(sorted).map(i -> e[i]).toArray()), batch.length, 1));
    }

    static float[] share(int[] events) {
        int count = Math.max(1, Arrays.stream(events).sum());
        var share = new float[events.length];
        for (int i = 0; i < events.length; i++) {
            share[i] = events[i] / (float) count;
        }
        return share;
    }

    /** Each one who died, and somebody who was still there at that time. */
    private Tensor pairs(int[] batch) {
        int n = batch.length;
        var both = Arrays.copyOf(batch, 2 * n);
        for (int i = 0; i < n; i++) {
            int from = firstAt(t[batch[i]]);
            both[n + i] = order[from + random.nextInt(order.length - from)];
        }
        Tensor people = people(both);
        if (kind == Kind.COX_TIME) { // both at the time when the one died
            var when = new float[2 * n];
            for (int i = 0; i < 2 * n; i++) {
                when[i] = scaled(t[batch[i % n]]);
            }
            people = Tensor.cat(1, people, Tensor.of(when, 2 * n, 1));
        }
        Tensor said = network.forward(people);
        return Losses.coxCc(said.narrow(0, 0, n), said.narrow(0, n, n));
    }

    /** Where in the order the people with at least this time begin. */
    private int firstAt(double time) {
        int low = 0;
        int high = order.length;
        while (low < high) {
            int middle = (low + high) / 2;
            if (t[order[middle]] < time) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        return low;
    }

    private float scaled(double time) {
        return (float) ((time - meanTime) / deviationTime);
    }

    /** At all times, as pycox does it. @param features as {@link Study#features} gives them */
    public Curves curves(float[] features) {
        return curves(features, Integer.MAX_VALUE);
    }

    /** @param most for Cox: times that are close together become one, until there are no more than this */
    public Curves curves(float[] features, int most) {
        int people = features.length / study.width;
        if (kind == Kind.COX_TIME) {
            return withTime(features, people, most);
        }
        float[] said = network.say(Tensor.of(features, people, study.width));
        if (!kind.cox()) {
            return curves(kind, labels, said, people);
        }
        return cox(baselines.computeIfAbsent(most, m -> baseline(network.say(Tensor.of(x, t.length, study.width)), t, e).atMost(m)), said);
    }

    // ---- curves, on the CPU: a few numbers for each person

    static Curves curves(Kind kind, Labels labels, float[] said, int people) {
        int outputs = said.length / people;
        boolean pieces = kind == Kind.PC_HAZARD;
        double[] times = labels.fine(FINE);
        var alive = new float[times.length * people];
        var at = new double[labels.cuts.length]; // at each cut: alive, or for constant pieces all danger until then
        for (int i = 0; i < people; i++) {
            atCuts(kind, said, i * outputs, outputs, at);
            for (int r = 0; r < times.length; r++) {
                int c = r / FINE;
                double part = r % FINE / (double) FINE;
                double value = part == 0 ? at[c] : at[c] + part * (at[c + 1] - at[c]);
                alive[r * people + i] = (float) (pieces ? Math.exp(-value) : value);
            }
        }
        return new Curves(times, alive, people);
    }

    private static void atCuts(Kind kind, float[] said, int from, int outputs, double[] at) {
        switch (kind) {
            case BCE_SURV -> {
                for (int j = 0; j < outputs; j++) {
                    at[j] = sigmoid(said[from + j]);
                }
            }
            case LOGISTIC_HAZARD -> {
                double sum = 0;
                for (int j = 0; j < outputs; j++) {
                    sum += Math.log(1 - sigmoid(said[from + j]) + 1e-7);
                    at[j] = Math.exp(sum);
                }
            }
            case PC_HAZARD -> {
                at[0] = 0;
                for (int j = 0; j < outputs; j++) {
                    at[j + 1] = at[j] + Math.log1p(Math.exp(-Math.abs(said[from + j]))) + Math.max(0, said[from + j]);
                }
            }
            default -> {
                var parts = new double[outputs];
                double highest = 0; // of the last part, for later
                double sum = 0;
                for (int j = outputs - 1; j >= 0; j--) {
                    sum += said[from + j];
                    parts[j] = kind == Kind.MTLR ? sum : said[from + j];
                    highest = Math.max(highest, parts[j]);
                }
                double all = Math.exp(-highest);
                for (int j = 0; j < outputs; j++) {
                    parts[j] = Math.exp(parts[j] - highest);
                    all += parts[j];
                }
                double passed = 0;
                for (int j = 0; j < outputs; j++) {
                    passed += parts[j] / all;
                    at[j] = 1 - passed;
                }
            }
        }
    }

    private static double sigmoid(double x) {
        return 1 / (1 + Math.exp(-x));
    }

    /** At each time: the events, divided by the danger of all who were still there (Breslow, 1972). */
    private static Baseline baseline(float[] said, float[] t, int[] e) {
        Integer[] order = Scores.order(t);
        var times = new double[t.length];
        var danger = new double[t.length];
        int next = t.length;
        double there = 0;
        for (int i = t.length - 1; i >= 0; ) {
            float time = t[order[i]];
            int events = 0;
            for (; i >= 0 && t[order[i]] == time; i--) {
                there += Math.exp(said[order[i]]);
                events += e[order[i]];
            }
            times[--next] = time;
            danger[next] = events / there;
        }
        return new Baseline(Arrays.copyOfRange(times, next, t.length), Arrays.copyOfRange(danger, next, t.length));
    }

    private static Curves cox(Baseline baseline, float[] said) {
        int people = said.length;
        var alive = new float[baseline.times.length * people];
        double sum = 0;
        for (int r = 0; r < baseline.times.length; r++) {
            sum += baseline.danger[r];
            for (int i = 0; i < people; i++) {
                alive[r * people + i] = (float) Math.exp(-sum * Math.exp(said[i]));
            }
        }
        return new Curves(baseline.times, alive, people);
    }

    /** For the tests: the curves of these people, from what a network said of the others. */
    static Curves cox(float[] others, float[] t, int[] e, float[] said) {
        return cox(baseline(others, t, e), said);
    }

    // ---- Cox with time: the network answers for each person at each time

    private Curves withTime(float[] features, int people, int most) {
        Baseline baseline = baselines.computeIfAbsent(most, this::withTime);
        double[] times = baseline.times;
        double[] danger = baseline.danger;
        var alive = new float[times.length * people];
        ask(features, people, times, (r, i, said) -> alive[r * people + i] = (float) (danger[r] * Math.exp(said)));
        for (int i = 0; i < people; i++) {
            double sum = 0;
            for (int r = 0; r < times.length; r++) {
                sum += alive[r * people + i];
                alive[r * people + i] = (float) Math.exp(-sum);
            }
        }
        return new Curves(times, alive, people);
    }

    private Baseline withTime(int most) {
        double[] every = Arrays.stream(died).mapToDouble(i -> t[i]).distinct().toArray();
        var events = new double[every.length];
        for (int i : died) {
            events[Arrays.binarySearch(every, t[i])]++;
        }
        Baseline fewer = new Baseline(every, events).atMost(most);
        double[] times = fewer.times;
        var sums = new double[times.length];
        var from = new int[times.length];
        Arrays.setAll(from, r -> firstAt(times[r]));
        var sorted = new float[x.length];
        for (int i = 0; i < order.length; i++) {
            System.arraycopy(x, order[i] * study.width, sorted, i * study.width, study.width);
        }
        ask(sorted, t.length, times, (r, i, said) -> {
            if (i >= from[r]) {
                sums[r] += Math.exp(said);
            }
        });
        var danger = new double[times.length];
        Arrays.setAll(danger, r -> fewer.danger[r] / sums[r]);
        return new Baseline(times, danger);
    }

    private interface Answer {
        void take(int time, int person, float said);
    }

    /** The people stay on the GPU, and only the times change from one step to the next. */
    private void ask(float[] features, int people, double[] times, Answer answer) {
        int inputs = study.width;
        int step = Math.clamp(ROWS / people, 1, times.length);
        network.train(false);
        try (Tensor all = Tensor.persistent(Tensor.of(features, 1, people, inputs))) {
            for (int from = 0; from < times.length; from += step) {
                var when = new float[step];
                for (int r = 0; r < step; r++) { // the last step asks for the last time more than once, to keep its shape
                    when[r] = scaled(times[Math.min(from + r, times.length - 1)]);
                }
                Tensor at = Tensor.of(when, step, 1, 1);
                float[] said = Grad.inference(() -> {
                    Tensor rows = Tensor.cat(2, all.tile(step, 1, 1), at.tile(1, people, 1));
                    return network.forward(rows.reshape(step * people, inputs + 1));
                }).toFloatArray();
                for (int r = 0; r < step && from + r < times.length; r++) {
                    for (int i = 0; i < people; i++) {
                        answer.take(from + r, i, said[r * people + i]);
                    }
                }
            }
        } finally {
            network.train(true);
        }
    }

    @Override
    public void close() {
        optimizer.zeroGrad();
        network.close();
    }
}
