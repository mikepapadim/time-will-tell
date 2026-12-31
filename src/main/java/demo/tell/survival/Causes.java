package demo.tell.survival;

import java.util.Arrays;
import java.util.List;
import java.util.SplittableRandom;

import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.optim.Adam;

/** Not only when, but what from: DeepHit with several causes, of which only the first to come is seen. One network has a chance for each cause in each piece of time. */
public final class Causes implements AutoCloseable {

    /** How often it looks at everybody. */
    public static final int EPOCHS = 10;
    private static final int BATCH = 256;
    private static final int PIECES = 25;

    private final Study study;
    private final int causes;
    private final Labels labels;
    private final int pieces;
    private final Network network;
    private final Adam optimizer;
    private final SplittableRandom random;
    private final float[] x;
    private final int[] piece;
    private final int[] cause;
    private int[] all = {};
    private int next;

    public Causes(Study study, long seed) {
        this.study = study;
        causes = study.source.causes.size();
        x = study.features(study.train);
        float[] t = study.times(study.train);
        int[] e = study.events(study.train);
        cause = study.causes(study.train);
        labels = Labels.quantiles(t, e, PIECES);
        pieces = labels.cuts.length;
        piece = new int[t.length];
        Arrays.setAll(piece, i -> labels.discrete(t[i], e[i]));
        random = new SplittableRandom(seed);
        network = new Network(study.width, causes * pieces, true, 10 * seed + 7);
        optimizer = new Adam(network.parameters(), 0.01f);
    }

    /** Looks once at everybody. */
    public void learn() {
        do {
            learnSome();
        } while (next < all.length);
    }

    /** The next 256 people. @return true if everybody was looked at */
    public boolean learnSome() {
        if (next == all.length) {
            all = new int[piece.length];
            Arrays.setAll(all, i -> i);
            next = 0;
            for (int i = all.length - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                int swap = all[i];
                all[i] = all[j];
                all[j] = swap;
            }
        }
        int[] batch = Arrays.copyOfRange(all, next, Math.min(all.length, next + BATCH));
        var rows = new float[batch.length * study.width];
        var at = new int[batch.length];
        var from = new int[batch.length];
        for (int i = 0; i < batch.length; i++) {
            System.arraycopy(x, batch[i] * study.width, rows, i * study.width, study.width);
            at[i] = piece[batch[i]];
            from[i] = cause[batch[i]];
        }
        Tensor loss = loss(network.forward(Tensor.of(rows, batch.length, study.width)), at, from, causes);
        loss.backward();
        optimizer.step();
        loss.item(); // now it all runs, as one GPU plan
        optimizer.zeroGrad();
        next += batch.length;
        return next == all.length;
    }

    /** @param piece where each was last seen @param cause what they died from, beginning with 1, or 0 if they were alive */
    static Tensor loss(Tensor said, int[] piece, int[] cause, int causes) {
        int n = piece.length;
        int columns = said.dim(1) + 1; // the last is for later
        int pieces = said.dim(1) / causes;
        var possible = new float[n * columns];
        var until = new float[n * columns];
        var pairs = new float[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < columns; j++) {
                boolean later = j == columns - 1 || j % pieces > piece[i];
                boolean own = j < columns - 1 && j / pieces == cause[i] - 1;
                possible[i * columns + j] = (cause[i] == 0 ? later : own && j % pieces == piece[i]) ? 1 : 0;
                until[i * columns + j] = own && !later ? 1 : 0;
            }
            for (int j = 0; j < n; j++) {
                pairs[i * n + j] = cause[i] > 0 && (piece[i] < piece[j] || piece[i] == piece[j] && cause[j] == 0) ? 1 : 0;
            }
        }
        return Losses.causes(said, Tensor.of(possible, n, columns), Tensor.of(until, n, columns), Tensor.of(pairs, n, n));
    }

    /** For each cause: the chance not to have died from it by each time, as a curve for each person. */
    public List<Curves> curves(float[] features) {
        int people = features.length / study.width;
        return curves(network.say(Tensor.of(features, people, study.width)), labels.cuts, people, causes);
    }

    /** For somebody with these features: a row for each cause, the chance to have died from it by each of these times. */
    public float[][] chances(float[] features, double[] at) {
        return curves(features).stream().map(not -> {
            var chances = new float[at.length];
            for (int i = 0; i < at.length; i++) { // on a straight line from cut to cut
                int r = not.row(at[i]);
                double from = not.times()[r];
                double part = r + 1 < pieces && at[i] > from ? (at[i] - from) / (not.times()[r + 1] - from) : 0;
                chances[i] = (float) (1 - not.alive()[r] - (part == 0 ? 0 : part * (not.alive()[r + 1] - not.alive()[r])));
            }
            return chances;
        }).toArray(float[][]::new);
    }

    /** The share of people that it has looked at this time. */
    public double seen() {
        return next / (double) all.length;
    }

    static List<Curves> curves(float[] said, double[] times, int people, int causes) {
        int pieces = times.length;
        int outputs = causes * pieces;
        var not = new float[causes][outputs / causes * people];
        for (int i = 0; i < people; i++) {
            double highest = 0; // of the last part, for later
            for (int j = 0; j < outputs; j++) {
                highest = Math.max(highest, said[i * outputs + j]);
            }
            double sum = Math.exp(-highest);
            for (int j = 0; j < outputs; j++) {
                sum += Math.exp(said[i * outputs + j] - highest);
            }
            for (int c = 0; c < causes; c++) {
                double passed = 0;
                for (int r = 0; r < pieces; r++) {
                    passed += Math.exp(said[i * outputs + c * pieces + r] - highest) / sum;
                    not[c][r * people + i] = (float) (1 - passed);
                }
            }
        }
        return Arrays.stream(not).map(alive -> new Curves(times, alive, people)).toList();
    }

    /** For each cause: of two people, who dies from it first? As in the example of pycox, all others count as last seen alive. */
    public double[] concordance(int[] who) {
        List<Curves> curves = curves(study.features(who));
        int[] from = study.causes(who);
        var concordance = new double[causes];
        for (int c = 0; c < causes; c++) {
            int number = c + 1;
            concordance[c] = Scores.of(curves.get(c), study.times(who), Arrays.stream(from).map(f -> f == number ? 1 : 0).toArray()).concordance();
        }
        return concordance;
    }

    @Override
    public void close() {
        optimizer.zeroGrad();
        network.close();
    }
}
