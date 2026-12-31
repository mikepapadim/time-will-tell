package demo.tell.survival;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;

import ai.beestream.jitnn.JitnnRuntime;
import tools.jackson.databind.ObjectMapper;

/** Trains {@link Causes} 25 times, on the same people as pycox did, and compares the means with reference/trained_causes.jsonl. */
class CompareCauses {

    public static void main(String[] args) throws Exception {
        JitnnRuntime.reservePlans(64);
        var pycox = new double[3];
        for (String line : Files.readAllLines(Path.of("reference/trained_causes.jsonl"))) {
            var scores = new ObjectMapper().readTree(line).get("concordance");
            Arrays.setAll(pycox, c -> pycox[c] + scores.get(c).asDouble() / 25);
        }
        var java = new double[3];
        for (int run = 0; run < 25; run++) {
            Study study = Study.load(Study.Source.FLCHAIN, run % 5);
            try (Causes causes = new Causes(study, run)) {
                for (int epoch = 0; epoch < Causes.EPOCHS; epoch++) {
                    causes.learn();
                }
                double[] scores = causes.concordance(study.test);
                Arrays.setAll(java, c -> java[c] + scores[c] / 25);
            }
        }
        for (int c = 0; c < 3; c++) {
            System.out.printf("%s | %.4f %.4f %+.4f %s%n", Study.Source.FLCHAIN.causes.get(c), pycox[c], java[c], java[c] - pycox[c], Math.abs(java[c] - pycox[c]) <= 0.01 ? "ok" : "TOO FAR");
        }
        System.exit(0);
    }
}
