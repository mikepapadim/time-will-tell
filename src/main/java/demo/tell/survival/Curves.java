package demo.tell.survival;

import java.util.Arrays;

/** The chance to be alive after each of these times: a row for each time, a column for each person. */
public record Curves(double[] times, float[] alive, int people) {

    /** The last row that is not after this time, as pycox reads its curves. */
    public int row(double time) {
        int found = Arrays.binarySearch(times, time);
        return Math.clamp(found >= 0 ? found : -found - 2, 0, times.length - 1);
    }

    public int[] rows(float[] at) {
        var rows = new int[at.length];
        for (int i = 0; i < at.length; i++) {
            rows[i] = row(at[i]);
        }
        return rows;
    }

    /** The curve of the first person at other times; 1 before it begins. */
    public float[] at(double[] others) {
        var at = new float[others.length];
        for (int i = 0; i < at.length; i++) {
            at[i] = others[i] < times[0] ? 1 : alive[row(others[i]) * people];
        }
        return at;
    }

    /** The area below the curve up to the last time that all studies have: how long, on average, up to there. */
    public float[] expected(double end) {
        var area = new double[people];
        double from = 0;
        for (int r = -1; r < times.length; r++) {
            double to = r + 1 < times.length ? Math.min(end, times[r + 1]) : end;
            if (to > from) {
                for (int i = 0; i < people; i++) {
                    area[i] += (to - from) * (r < 0 ? 1 : alive[r * people + i]);
                }
                from = to;
            }
        }
        var expected = new float[people];
        for (int i = 0; i < people; i++) {
            expected[i] = (float) area[i];
        }
        return expected;
    }
}
