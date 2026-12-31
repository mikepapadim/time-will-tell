package demo.tell.survival;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** How good curves are. The kernels look at each person; the plain Java around them does the rest. Both are as in pycox. */
public final class Scores {

    /** @param concordance of two people, how often the one who died first had the lower curve: 0.5 is a guess, 1 is always
     * @param brier how far the curves are from what happened, over all times: 0 is perfect, 0.25 is always saying one half */
    public record Score(double concordance, double brier) {
    }

    /** Times for the Brier score. An odd number: Simpson's rule takes them in pairs. */
    static final int TIMES = 101;

    private Scores() {
    }

    // tag::scores[]
    /** Compares one person with all others, at the time when the one was last seen. */
    static void concordance(KernelContext context, FloatArray alive, IntArray row, FloatArray t, IntArray e, FloatArray right, FloatArray pairs, int people) {
        compare(context.globalIdx, alive, row, t, e, right, pairs, people);
    }

    private static void compare(int one, FloatArray alive, IntArray row, FloatArray t, IntArray e, FloatArray right, FloatArray pairs, int people) {
        int start = row.get(one) * people;
        float mine = alive.get(start + one);
        float time = t.get(one);
        int died = e.get(one);
        float good = 0;
        float all = 0;
        for (int other = 0; other < people; other++) {
            boolean later = time < t.get(other);
            boolean same = time == t.get(other) && other != one;
            int alsoDied = e.get(other);
            float theirs = alive.get(start + other);
            float half = mine == theirs ? 0.5f : 0;
            if (died == 1 && (later || same && alsoDied == 0)) {
                all += 1;
                good += mine < theirs ? 1 : half;
            } else if (same && died == 1) { // both: they should have the same curve
                all += 1;
                good += 0.5f + half;
            } else if (same && alsoDied == 1) {
                all += 1;
                good += mine > theirs ? 1 : half;
            }
        }
        right.set(one, good);
        pairs.set(one, all);
    }

    /** At one time, over all people. Those who left early are missing from later times, so the others count for more. */
    static void brier(KernelContext context, FloatArray alive, IntArray rowAt, FloatArray at, FloatArray weightAt, FloatArray t, IntArray e, FloatArray weight, FloatArray wrong, FloatArray weights, int people) {
        judge(context.globalIdx, alive, rowAt, at, weightAt, t, e, weight, wrong, weights, people);
    }

    private static void judge(int time, FloatArray alive, IntArray rowAt, FloatArray at, FloatArray weightAt, FloatArray t, IntArray e, FloatArray weight, FloatArray wrong, FloatArray weights, int people) {
        int start = rowAt.get(time) * people;
        float now = at.get(time);
        float sum = 0;
        float all = 0;
        for (int i = 0; i < people; i++) {
            float chance = alive.get(start + i);
            if (t.get(i) > now) {
                sum += (1 - chance) * (1 - chance) * weightAt.get(time);
                all += weightAt.get(time);
            } else if (e.get(i) == 1) {
                sum += chance * chance * weight.get(i);
                all += weight.get(i);
            }
        }
        wrong.set(time, sum);
        weights.set(time, all);
    }
    // end::scores[]

    /** @param curves of these people, in the same order */
    public static synchronized Score of(Curves curves, float[] t, int[] e) {
        int people = t.length;
        float first = t[0];
        float last = t[0];
        for (float time : t) {
            first = Math.min(first, time);
            last = Math.max(last, time);
        }
        var at = new double[TIMES];
        var here = new float[TIMES];
        for (int i = 0; i < TIMES; i++) {
            at[i] = i == TIMES - 1 ? last : first + i * ((double) (last - first) / (TIMES - 1)); // rounded as numpy does
            here[i] = (float) at[i];
            if (here[i] > at[i]) {
                here[i] = Math.nextDown(here[i]); // the times of people are floats, so t > at stays the same
            }
        }
        // the share still being watched, just before each person was last seen
        Labels.KaplanMeier watched = Labels.KaplanMeier.of(t, e, 0);
        var weight = new float[people];
        for (int i = 0; i < people; i++) {
            int found = Arrays.binarySearch(watched.times(), t[i]);
            weight[i] = (float) (1 / watched.alive()[Math.max(0, found - 1)]);
        }
        var weightAt = new float[TIMES];
        var rowAt = new int[TIMES];
        for (int i = 0; i < TIMES; i++) {
            int found = Arrays.binarySearch(watched.times(), at[i]);
            double share = watched.alive()[Math.max(0, found >= 0 ? found : -found - 2)];
            weightAt[i] = share > 0 ? (float) (1 / share) : 0; // 0 only at the end, when nobody is left to weigh
            rowAt[i] = curves.row(at[i]);
        }
        Judge judge = JUDGES.computeIfAbsent(new Size(curves.times().length, people), Judge::new);
        judge.look(curves.alive(), curves.rows(t), t, e, rowAt, here, weightAt, weight);
        double good = 0;
        double all = 0;
        for (int i = 0; i < people; i++) {
            good += judge.right.get(i);
            all += judge.pairs.get(i);
        }
        double area = 0;
        for (int i = 0; i < TIMES; i++) {
            double value = judge.wrong.get(i) / judge.weights.get(i);
            area += value * (i == 0 || i == TIMES - 1 ? 1 : i % 2 == 1 ? 4 : 2);
        }
        return new Score(good / all, area / (3 * (TIMES - 1)));
    }

    private record Size(int rows, int people) {
    }

    /** One for each size of curves, for as long as the program runs: closing a plan of TornadoVM while jitNN closes networks led to reads of freed memory on the GPU. */
    private static final Map<Size, Judge> JUDGES = new HashMap<>();

    /** The arrays of the kernels, and the plan that runs them. */
    private static final class Judge {

        final int people;
        final FloatArray alive;
        final IntArray row;
        final FloatArray t;
        final IntArray e;
        final IntArray rowAt = new IntArray(TIMES);
        final FloatArray at = new FloatArray(TIMES);
        final FloatArray weightAt = new FloatArray(TIMES);
        final FloatArray weight;
        final FloatArray right;
        final FloatArray pairs;
        final FloatArray wrong = new FloatArray(TIMES);
        final FloatArray weights = new FloatArray(TIMES);
        private TornadoExecutionPlan plan;

        Judge(Size size) {
            people = size.people;
            alive = new FloatArray(size.rows * people);
            row = new IntArray(people);
            t = new FloatArray(people);
            e = new IntArray(people);
            weight = new FloatArray(people);
            right = new FloatArray(people);
            pairs = new FloatArray(people);
        }

        void look(float[] alive, int[] row, float[] t, int[] e, int[] rowAt, float[] at, float[] weightAt, float[] weight) {
            put(alive, this.alive);
            put(t, this.t);
            put(at, this.at);
            put(weightAt, this.weightAt);
            put(weight, this.weight);
            put(row, this.row);
            put(e, this.e);
            put(rowAt, this.rowAt);
            if (JitnnRuntime.backend() == Backend.TORNADO) {
                if (plan == null) {
                    plan = plan();
                }
                plan.execute();
                return;
            }
            for (int i = 0; i < people; i++) { // the same methods, one person after the other
                compare(i, this.alive, this.row, this.t, this.e, right, pairs, people);
            }
            for (int i = 0; i < TIMES; i++) {
                judge(i, this.alive, this.rowAt, this.at, this.weightAt, this.t, this.e, this.weight, wrong, weights, people);
            }
        }

        private static void put(float[] from, FloatArray to) {
            MemorySegment.copy(from, 0, to.getSegment(), ValueLayout.JAVA_FLOAT, 0, from.length);
        }

        private static void put(int[] from, IntArray to) {
            MemorySegment.copy(from, 0, to.getSegment(), ValueLayout.JAVA_INT, 0, from.length);
        }

        private TornadoExecutionPlan plan() {
            var context = new KernelContext();
            ImmutableTaskGraph graph = new TaskGraph("scores")
                    .transferToDevice(DataTransferMode.EVERY_EXECUTION, alive, row, t, e, rowAt, at, weightAt, weight)
                    .task("concordance", Scores::concordance, context, alive, row, t, e, right, pairs, people)
                    .task("brier", Scores::brier, context, alive, rowAt, at, weightAt, t, e, weight, wrong, weights, people)
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, right, pairs, wrong, weights).snapshot();
            var grid = new GridScheduler();
            grid.addWorkerGrid("scores.concordance", new WorkerGrid1D(people));
            grid.addWorkerGrid("scores.brier", new WorkerGrid1D(TIMES));
            var plan = new TornadoExecutionPlan(graph);
            plan.withGridScheduler(grid);
            return plan;
        }
    }

    static Integer[] order(float[] t) {
        var order = new Integer[t.length];
        Arrays.setAll(order, i -> i);
        Arrays.sort(order, (a, b) -> Float.compare(t[a], t[b]));
        return order;
    }
}
