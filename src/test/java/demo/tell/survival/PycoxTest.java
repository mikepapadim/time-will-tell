package demo.tell.survival;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Map;

import ai.beestream.jitnn.Tensor;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/** Everything against pycox 0.3.0: reference/values.py wrote the numbers. The largest error may be 1e-4 of the largest number. */
class PycoxTest {

    private static final double TOLERANCE = 1e-4;
    private static JsonNode pycox;

    @BeforeAll
    static void read() throws Exception {
        try (var in = PycoxTest.class.getResourceAsStream("/pycox.json")) {
            pycox = new ObjectMapper().readTree(in);
        }
    }

    private static float[] floats(JsonNode node) {
        var floats = new float[node.size()];
        for (int i = 0; i < floats.length; i++) {
            floats[i] = (float) node.get(i).asDouble();
        }
        return floats;
    }

    private static int[] ints(JsonNode node) {
        var ints = new int[node.size()];
        for (int i = 0; i < ints.length; i++) {
            ints[i] = node.get(i).asInt();
        }
        return ints;
    }

    private static void close(JsonNode expected, float[] actual, String what) {
        float[] numbers = floats(expected);
        assertEquals(numbers.length, actual.length, what);
        float largest = 0;
        for (float number : numbers) {
            largest = Math.max(largest, Math.abs(number));
        }
        assertTrue(largest > 0, what);
        for (int i = 0; i < numbers.length; i++) {
            assertEquals(numbers[i], actual[i], TOLERANCE * largest, what + " " + i);
        }
    }

    private static void check(Method.Kind kind, Tensor loss, Tensor... leaves) {
        loss.backward();
        JsonNode expected = pycox.get(kind.name());
        double value = expected.get("loss").asDouble();
        assertEquals(value, loss.item(), TOLERANCE * Math.abs(value), kind + " loss");
        for (int i = 0; i < leaves.length; i++) {
            close(expected.get("gradients").get(i), leaves[i].grad().toFloatArray(), kind + " gradient");
        }
    }

    @ParameterizedTest
    @EnumSource(value = Method.Kind.class, names = "COX.*", mode = EnumSource.Mode.MATCH_NONE)
    void lossesOfPieces(Method.Kind kind) {
        int n = pycox.get("n").asInt();
        int m = pycox.get("m").asInt();
        Tensor said = Tensor.of(floats(pycox.get("phi")), n, m).requiresGrad(true);
        Targets targets = Targets.of(kind, ints(pycox.get("idx")), floats(pycox.get("events")), floats(pycox.get("frac")), m);
        check(kind, Method.loss(kind, said, targets), said);
    }

    @Test
    void causes() {
        int n = pycox.get("n").asInt();
        int m = pycox.get("m").asInt();
        float[] phi = floats(pycox.get("phi"));
        Tensor said = Tensor.of(phi, n, m).requiresGrad(true);
        Tensor loss = Causes.loss(said, ints(pycox.get("idxOfFour")), ints(pycox.get("causes")), 3);
        loss.backward();
        double value = pycox.get("CAUSES").get("loss").asDouble();
        assertEquals(value, loss.item(), TOLERANCE * value);
        close(pycox.get("CAUSES").get("gradients").get(0), said.grad().toFloatArray(), "gradient of causes");
        var curves = new float[n * m];
        for (int c = 0; c < 3; c++) {
            System.arraycopy(Causes.curves(phi, new double[] { 0, 1, 2, 3 }, n, 3).get(c).alive(), 0, curves, c * n * m / 3, n * m / 3);
        }
        close(pycox.get("curves").get("CAUSES"), curves, "curves of causes");
    }

    private static float[] column(int c) {
        float[] phi = floats(pycox.get("phi"));
        int m = pycox.get("m").asInt();
        var column = new float[phi.length / m];
        for (int i = 0; i < column.length; i++) {
            column[i] = phi[i * m + c];
        }
        return column;
    }

    @Test
    void lossOfCox() {
        float[] said = column(0);
        float[] t = floats(pycox.get("durations"));
        float[] events = floats(pycox.get("events"));
        Integer[] order = Scores.order(t);
        int n = t.length;
        var turned = new int[n];
        Arrays.setAll(turned, i -> order[n - 1 - i]);
        Tensor leaf = Tensor.of(said, n, 1).requiresGrad(true);
        Tensor sorted = leaf.indexSelect(0, Tensor.of(turned, n));
        check(Method.Kind.COX_PH, Losses.coxPh(sorted, Tensor.of(Method.share(Arrays.stream(turned).map(i -> (int) events[i]).toArray()), n, 1)), leaf);
    }

    @Test
    void lossOfPairs() {
        Tensor died = Tensor.of(column(0), 64, 1).requiresGrad(true);
        Tensor other = Tensor.of(column(1), 64, 1).requiresGrad(true);
        check(Method.Kind.COX_CC, Losses.coxCc(died, other), died, other);
    }

    @ParameterizedTest
    @EnumSource(value = Method.Kind.class, names = "COX.*", mode = EnumSource.Mode.MATCH_NONE)
    void curvesOfPieces(Method.Kind kind) {
        int n = pycox.get("n").asInt();
        int m = pycox.get("m").asInt();
        double[] index = new double[m + 1];
        Arrays.setAll(index, i -> pycox.get("index").get(i).asDouble());
        boolean pieces = kind == Method.Kind.PC_HAZARD;
        Curves curves = Method.curves(kind, Labels.at(pieces ? index : Arrays.copyOf(index, m)), floats(pycox.get("phi")), n);
        assertArrayEquals(doubles(pycox.get(pieces ? "gridPc" : "grid")), curves.times(), 1e-9);
        close(pycox.get("curves").get(kind.name()), curves.alive(), kind + " curves");
    }

    private static double[] doubles(JsonNode node) {
        var doubles = new double[node.size()];
        Arrays.setAll(doubles, i -> node.get(i).asDouble());
        return doubles;
    }

    @Test
    void curvesOfCox() {
        JsonNode scores = pycox.get("scores");
        JsonNode baseline = pycox.get("baseline");
        float[] g = floats(baseline.get("g"));
        Curves curves = Method.cox(g, floats(scores.get("t")), ints(scores.get("e")), Arrays.copyOf(g, 20));
        assertArrayEquals(doubles(baseline.get("times")), curves.times(), 1e-9);
        close(baseline.get("surv"), curves.alive(), "Cox curves");
    }

    @Test
    void scores() {
        JsonNode scores = pycox.get("scores");
        float[] t = floats(scores.get("t"));
        Scores.Score score = Scores.of(new Curves(doubles(scores.get("steps")), floats(scores.get("surv")), t.length), t, ints(scores.get("e")));
        assertEquals(scores.get("concordance").asDouble(), score.concordance(), 1e-9);
        assertEquals(scores.get("integrated").asDouble(), score.brier(), TOLERANCE * score.brier());
        assertEquals(scores.get("integratedSurprise").asDouble(), score.surprise(), TOLERANCE * score.surprise());
        close(scores.get("brier"), score.wrong(), "Brier score at each time");
        close(scores.get("surprise"), score.surprised(), "log-likelihood at each time");
    }

    @ParameterizedTest
    @EnumSource(Study.Source.class)
    void labels(Study.Source source) throws Exception {
        Study study = Study.load(source, 0);
        JsonNode expected = pycox.get("labels").get(source.name().toLowerCase());
        assertArrayEquals(ints(expected.get("train")), Arrays.copyOf(study.train, 20));
        close(expected.get("x"), study.features(Arrays.copyOf(study.test, 5)), "features");
        float[] t = study.times(study.train);
        int[] e = study.events(study.train);
        for (var entry : Map.of("discrete", 25, "pieces", 26).entrySet()) {
            JsonNode transform = expected.get(entry.getKey());
            Labels labels = Labels.quantiles(t, e, entry.getValue());
            assertArrayEquals(doubles(transform.get("cuts")), labels.cuts, 1e-5);
            for (int i = 0; i < 500; i++) {
                int piece = transform.get("idx").get(i).asInt();
                if (entry.getKey().equals("discrete")) {
                    assertEquals(piece, labels.discrete(t[i], e[i]), "time " + t[i]);
                } else if (t[i] > 0) {
                    assertEquals(piece, labels.piece(t[i]), "time " + t[i]);
                    assertEquals(transform.get("frac").get(i).asDouble(), labels.fraction(t[i]), 1e-5);
                }
            }
        }
    }
}
