package demo.tell.survival;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.SplittableRandom;
import java.util.stream.Stream;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/** Runs where the demo runs: on the GPU if there is one. */
class MethodTest {

    @ParameterizedTest
    @EnumSource(Method.Kind.class)
    void learns(Method.Kind kind) throws Exception {
        Study study = Study.load(Study.Source.METABRIC, 0);
        float[] test = study.features(study.test);
        try (Method method = new Method(kind, study, 1)) {
            for (int epoch = 0; epoch < study.source.epochs; epoch++) {
                method.learn();
            }
            Curves curves = method.curves(test);
            Scores.Score score = Scores.of(curves, study.times(study.test), study.events(study.test));
            System.out.printf("%s: concordance %.3f, Brier score %.3f%n", kind, score.concordance(), score.brier());
            assertTrue(score.concordance() > 0.58 && score.brier() < 0.2, kind + " " + score);
            // one person alone gets the same curve as among others
            float[] alone = method.curves(Arrays.copyOf(test, study.width)).at(curves.times());
            for (int r = 0; r < alone.length; r++) {
                assertEquals(curves.alive()[r * curves.people()], alone[r], 1e-4);
            }
            // fewer times: nearly as good
            Scores.Score fewer = Scores.of(method.curves(test, 250), study.times(study.test), study.events(study.test));
            assertEquals(score.concordance(), fewer.concordance(), 0.005);
        }
    }

    @Test
    void scoresAreTheSameOnTheCpu() {
        var random = new SplittableRandom(5);
        int people = 700;
        var t = new float[people];
        var e = new int[people];
        for (int i = 0; i < people; i++) {
            t[i] = 1 + random.nextInt(90); // many at the same time
            e[i] = random.nextInt(3) > 0 ? 1 : 0;
        }
        double[] times = random.ints(40, 0, 90).distinct().sorted().asDoubleStream().toArray();
        var alive = new float[times.length * people];
        for (int i = 0; i < alive.length; i++) {
            alive[i] = random.nextInt(100) / 100f;
        }
        var curves = new Curves(times, alive, people);
        Scores.Score here = Scores.of(curves, t, e);
        Scores.Score plain = JitnnRuntime.with(Backend.REFERENCE, () -> Scores.of(curves, t, e));
        assertEquals(plain.concordance(), here.concordance(), 1e-9);
        assertEquals(plain.brier(), here.brier(), 1e-5 * plain.brier());
    }

    @Test
    void splitsHaveNobodyTwice() throws Exception {
        for (Study.Source source : Study.Source.values()) {
            Study study = Study.load(source, 3);
            int[] all = Stream.of(study.train, study.validation, study.test).flatMapToInt(Arrays::stream).sorted().toArray();
            var expected = new int[study.people];
            Arrays.setAll(expected, i -> i);
            assertArrayEquals(expected, all);
        }
    }
}
