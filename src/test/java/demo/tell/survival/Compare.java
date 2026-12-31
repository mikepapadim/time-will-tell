package demo.tell.survival;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import ai.beestream.jitnn.JitnnRuntime;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

/** Trains all nine 25 times, on the same people as pycox did, and compares the means. {@code Compare [study] [method...]}; it needs reference/trained.jsonl. */
class Compare {

    private static final double LIMIT = 0.01;
    private static final int RUNS = 25;

    public static void main(String[] args) throws Exception {
        JitnnRuntime.reservePlans(64);
        List<JsonNode> pycox = new ArrayList<>();
        for (String line : Files.readAllLines(Path.of("reference/trained.jsonl"))) {
            pycox.add(new ObjectMapper().readTree(line));
        }
        List<String> wanted = List.of(args);
        System.out.println("study method | concordance: pycox, Java, difference | Brier score: pycox, Java | s to learn, s for curves of the test people");
        for (Study.Source source : Study.Source.values()) {
            for (Method.Kind kind : Method.Kind.values()) {
                if (!wanted.isEmpty() && !(wanted.contains(source.name()) && (wanted.size() == 1 || wanted.contains(kind.name())))) {
                    continue;
                }
                double concordance = 0;
                double brier = 0;
                double learning = 0;
                double drawing = 0;
                double early = 0;
                for (int run = 0; run < RUNS; run++) {
                    Study study = Study.load(source, run % 5);
                    try (Method method = new Method(kind, study, run)) {
                        long begin = System.nanoTime();
                        for (int epoch = 0; epoch < source.epochs; epoch++) {
                            method.learn();
                        }
                        long learned = System.nanoTime();
                        Curves curves = method.curves(study.features(study.test));
                        long drawn = System.nanoTime();
                        Scores.Score score = Scores.of(curves, study.times(study.test), study.events(study.test));
                        concordance += score.concordance() / RUNS;
                        early += run < 5 ? score.concordance() / 5 : 0;
                        brier += score.brier() / RUNS;
                        learning = (learned - begin) / 1e9; // of the last, when all is compiled
                        drawing = (drawn - learned) / 1e9;
                    }
                }
                double theirs = mean(pycox, source, kind, "concordance", RUNS);
                double first = early - mean(pycox, source, kind, "concordance", 5);
                System.out.printf("%s %s | %.4f %.4f %+.4f %s, first five %+.4f | %.4f %.4f | %.2f %.2f%n", source, kind, theirs, concordance, concordance - theirs,
                        Math.abs(concordance - theirs) <= LIMIT ? "ok" : "TOO FAR", first, mean(pycox, source, kind, "brier", RUNS), brier, learning, drawing);
            }
        }
        System.exit(0);
    }

    private static double mean(List<JsonNode> pycox, Study.Source source, Method.Kind kind, String what, int runs) {
        return pycox.stream().filter(n -> n.get("study").asString().equalsIgnoreCase(source.name()) && n.get("method").asString().equals(kind.name()) && n.get("seed").asInt() < runs)
                .mapToDouble(n -> n.get(what).asDouble()).average().orElse(Double.NaN);
    }
}
