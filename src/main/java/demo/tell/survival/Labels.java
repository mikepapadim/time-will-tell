package demo.tell.survival;

import java.util.Arrays;

/** Cuts time into pieces, so that a network can have one output for each. */
final class Labels {

    /** The share of people who had no event by each time (Kaplan and Meier, 1958). It starts with 1 at time 0. */
    record KaplanMeier(double[] times, double[] alive) {

        static KaplanMeier of(float[] t, int[] e, int event) {
            Integer[] order = Scores.order(t);
            var times = new double[t.length + 1];
            var alive = new double[t.length + 1];
            int count = 0;
            if (t[order[0]] > 0) {
                alive[count++] = 1;
            }
            double now = 1;
            for (int i = 0; i < t.length; ) {
                int next = i;
                int events = 0;
                while (next < t.length && t[order[next]] == t[order[i]]) {
                    events += e[order[next++]] == event ? 1 : 0;
                }
                now *= 1 - events / (double) (t.length - i);
                times[count] = t[order[i]];
                alive[count++] = now;
                i = next;
            }
            return new KaplanMeier(Arrays.copyOf(times, count), Arrays.copyOf(alive, count));
        }
    }

    final double[] cuts;

    private Labels(double[] cuts) {
        this.cuts = cuts;
    }

    static Labels at(double... cuts) {
        return new Labels(cuts);
    }

    /** About as many events between any two cuts. */
    static Labels quantiles(float[] t, int[] e, int count) {
        KaplanMeier km = KaplanMeier.of(t, e, 1);
        double low = km.alive[km.alive.length - 1];
        double high = km.alive[0];
        var cuts = new double[count];
        for (int c = 0; c < count; c++) {
            double share = c == count - 1 ? low : high - (high - low) * c / (count - 1);
            int row = km.alive.length - 1; // the last time with at least this share
            while (row > 0 && km.alive[row] < share) {
                row--;
            }
            cuts[c] = km.times[row];
        }
        cuts[0] = 0;
        cuts[count - 1] = km.times[km.times.length - 1];
        return new Labels(Arrays.stream(cuts).distinct().toArray());
    }

    /** The first cut that is not before this time. */
    private int right(double t) {
        int found = Arrays.binarySearch(cuts, t);
        return Math.min(found >= 0 ? found : -found - 1, cuts.length - 1);
    }

    /** An event counts for the cut after it, and who was last seen alive counts for the cut before. */
    int discrete(double t, int e) {
        int right = right(t);
        return e == 1 || cuts[right] <= t ? right : right - 1;
    }

    /** The piece that this time is in. */
    int piece(double t) {
        return Math.max(0, right(t) - 1);
    }

    /** How much of its piece had passed. */
    double fraction(double t) {
        int right = right(t);
        return right == 0 ? 0 : 1 - (cuts[right] - t) / (cuts[right] - cuts[right - 1]);
    }

    /** @return the cuts, and {@code sub} - 1 times between each two */
    double[] fine(int sub) {
        var fine = new double[(cuts.length - 1) * sub + 1];
        for (int i = 0; i < fine.length; i++) {
            int c = i / sub;
            fine[i] = i % sub == 0 ? cuts[c] : cuts[c] + (cuts[c + 1] - cuts[c]) * (i % sub) / sub;
        }
        return fine;
    }
}
