package demo.tell.survival;

import java.util.Arrays;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.CustomOp;
import ai.beestream.jitnn.DType;
import ai.beestream.jitnn.JitnnRuntime;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.engine.Emitter;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/** How good curves are. The kernels look at each person; the plain Java around them does the rest. Both are as in pycox. */
public final class Scores {

    /** @param concordance of two people, how often the one who died first had the lower curve: 0.5 is a guess, 1 is always
     * @param brier how far the curves are from what happened, over all times: 0 is perfect, 0.25 is always saying one half
     * @param surprise the same with a logarithm, which punishes those who were sure and wrong: the negative binomial log-likelihood of pycox
     * @param times from the first to the last time @param wrong the Brier score at each of them @param surprised the other at each of them */
    public record Score(double concordance, double brier, double surprise, double[] times, float[] wrong, float[] surprised) {
    }

    /** Times for the Brier score. An odd number: Simpson's rule takes them in pairs. */
    static final int TIMES = 101;

    private static final float LITTLE = 1e-7f;

    private Scores() {
    }

    // tag::scores[]
    /** Compares one person with all others, at the time when the one was last seen. */
    static void concordance(KernelContext context, FloatArray alive, IntArray row, FloatArray t, IntArray e, FloatArray right, FloatArray pairs, int people) {
        if (context.globalIdx < people) { // the grid may be larger
            compare(context.globalIdx, alive, row, t, e, right, pairs, people);
        }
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
    static void brier(KernelContext context, FloatArray alive, IntArray rowAt, FloatArray at, FloatArray weightAt, FloatArray t, IntArray e, FloatArray weight, FloatArray wrong, FloatArray surprise, FloatArray weights, int people) {
        if (context.globalIdx < TIMES) {
            judge(context.globalIdx, alive, rowAt, at, weightAt, t, e, weight, wrong, surprise, weights, people);
        }
    }

    private static void judge(int time, FloatArray alive, IntArray rowAt, FloatArray at, FloatArray weightAt, FloatArray t, IntArray e, FloatArray weight, FloatArray wrong, FloatArray surprise, FloatArray weights, int people) {
        int start = rowAt.get(time) * people;
        float now = at.get(time);
        float sum = 0;
        float logs = 0;
        float all = 0;
        for (int i = 0; i < people; i++) {
            float chance = alive.get(start + i);
            if (t.get(i) > now) {
                sum += (1 - chance) * (1 - chance) * weightAt.get(time);
                logs -= TornadoMath.log(TornadoMath.max(chance, LITTLE)) * weightAt.get(time);
                all += weightAt.get(time);
            } else if (e.get(i) == 1) {
                sum += chance * chance * weight.get(i);
                logs -= TornadoMath.log(TornadoMath.max(1 - chance, LITTLE)) * weight.get(i);
                all += weight.get(i);
            }
        }
        wrong.set(time, sum);
        surprise.set(time, logs);
        weights.set(time, all);
    }
    // end::scores[]

    /** @param curves of these people, in the same order */
    public static Score of(Curves curves, float[] t, int[] e) {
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
        float[] right;
        float[] pairs;
        float[] wrong;
        float[] surprise;
        float[] weights;
        if (JitnnRuntime.backend() == Backend.TORNADO) {
            Tensor alive = Tensor.of(curves.alive(), curves.times().length, people);
            Tensor times = Tensor.of(t, people);
            Tensor died = Tensor.of(e, people);
            Tensor[] compared = CONCORDANCE.applyAll(null, null, alive, Tensor.of(curves.rows(t), people), times, died);
            Tensor[] judged = BRIER.applyAll(null, null, alive, Tensor.of(rowAt, TIMES), Tensor.of(here, TIMES), Tensor.of(weightAt, TIMES), times, died, Tensor.of(weight, people));
            right = compared[0].toFloatArray(); // now both run, as one GPU plan
            pairs = compared[1].toFloatArray();
            wrong = judged[0].toFloatArray();
            surprise = judged[1].toFloatArray();
            weights = judged[2].toFloatArray();
        } else { // the same methods, one person after the other
            FloatArray alive = FloatArray.fromArray(curves.alive());
            FloatArray times = FloatArray.fromArray(t);
            IntArray died = IntArray.fromArray(e);
            IntArray row = IntArray.fromArray(curves.rows(t));
            var all = new FloatArray[] {new FloatArray(people), new FloatArray(people), new FloatArray(TIMES), new FloatArray(TIMES), new FloatArray(TIMES)};
            for (int i = 0; i < people; i++) {
                compare(i, alive, row, times, died, all[0], all[1], people);
            }
            IntArray rows = IntArray.fromArray(rowAt);
            FloatArray when = FloatArray.fromArray(here);
            FloatArray heavyAt = FloatArray.fromArray(weightAt);
            FloatArray heavy = FloatArray.fromArray(weight);
            for (int i = 0; i < TIMES; i++) {
                judge(i, alive, rows, when, heavyAt, times, died, heavy, all[2], all[3], all[4], people);
            }
            right = all[0].toHeapArray();
            pairs = all[1].toHeapArray();
            wrong = all[2].toHeapArray();
            surprise = all[3].toHeapArray();
            weights = all[4].toHeapArray();
        }
        double good = 0;
        double all = 0;
        for (int i = 0; i < people; i++) {
            good += right[i];
            all += pairs[i];
        }
        for (int i = 0; i < TIMES; i++) {
            wrong[i] /= weights[i];
            surprise[i] /= weights[i];
        }
        return new Score(good / all, mean(wrong), mean(surprise), at, wrong, surprise);
    }

    /** Over all times, by Simpson's rule. */
    private static double mean(float[] values) {
        double area = 0;
        for (int i = 0; i < TIMES; i++) {
            area += values[i] * (i == 0 || i == TIMES - 1 ? 1.0 : i % 2 == 1 ? 4 : 2);
        }
        return area / (3 * (TIMES - 1));
    }

    /** What somebody knows who knows nothing of a person: the same curve for everybody, from those who were there to learn from (Kaplan and Meier, 1958). */
    public static Curves sameForAll(float[] t, int[] e, int people) {
        Labels.KaplanMeier all = Labels.KaplanMeier.of(t, e, 1);
        var alive = new float[all.times().length * people];
        for (int i = 0; i < alive.length; i++) {
            alive[i] = (float) all.alive()[i / people];
        }
        return new Curves(all.times(), alive, people);
    }

    /** Both kernels as operators of jitNN: it compiles them, and one engine owns all memory of the GPU. */
    private static final CustomOp CONCORDANCE = CustomOp.builder("concordance").inputs(DType.F32, DType.I32, DType.F32, DType.I32)
            .output((in, numbers) -> in[2].shape(), DType.F32).output((in, numbers) -> in[2].shape(), DType.F32)
            .launch((e, n) -> {
                FloatArray alive = e.f32(n.in(0)), t = e.f32(n.in(2)), right = e.f32(n.out(0)), pairs = e.f32(n.out(1));
                IntArray row = e.i32(n.in(1)), died = e.i32(n.in(3));
                int people = n.in(2).shape().dim(0);
                e.task(Emitter.grid1D(people), (graph, id) -> graph.task(id, Scores::concordance, e.context(), alive, row, t, died, right, pairs, people));
            }).build();
    private static final CustomOp BRIER = CustomOp.builder("brier").inputs(DType.F32, DType.I32, DType.F32, DType.F32, DType.F32, DType.I32, DType.F32)
            .output((in, numbers) -> in[1].shape(), DType.F32).output((in, numbers) -> in[1].shape(), DType.F32).output((in, numbers) -> in[1].shape(), DType.F32)
            .launch((e, n) -> {
                FloatArray alive = e.f32(n.in(0)), at = e.f32(n.in(2)), weightAt = e.f32(n.in(3)), t = e.f32(n.in(4)), weight = e.f32(n.in(6));
                FloatArray wrong = e.f32(n.out(0)), surprise = e.f32(n.out(1)), weights = e.f32(n.out(2));
                IntArray rowAt = e.i32(n.in(1)), died = e.i32(n.in(5));
                int people = n.in(4).shape().dim(0);
                e.task(Emitter.grid1D(TIMES), (graph, id) -> graph.task(id, Scores::brier, e.context(), alive, rowAt, at, weightAt, t, died, weight, wrong, surprise, weights, people));
            }).build();

    static Integer[] order(float[] t) {
        var order = new Integer[t.length];
        Arrays.setAll(order, i -> i);
        Arrays.sort(order, (a, b) -> Float.compare(t[a], t[b]));
        return order;
    }
}
