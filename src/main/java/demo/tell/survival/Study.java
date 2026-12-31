package demo.tell.survival;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;

/** People, what was known of them at the start, and what became of them. One row of x for each; e is 1 for a death, and 0 if they were alive when last seen, at time t. */
public final class Study {

    /** A column. If it has values, it is a group and they are its names; else it is a number. */
    public record Column(String name, String unit, List<String> values) {

        static Column number(String name, String unit) {
            return new Column(name, unit, List.of());
        }

        static Column flag(String name) {
            return new Column(name, "", List.of("no", "yes"));
        }
    }

    /** Where in the file the numbers start: the files have a fixed checksum, so their layout is known. */
    private record Part(int rows, int x, int t, int e) {
    }

    public enum Source {
        // the names of the columns are not in the files, see docs/data.md for where they come from
        SUPPORT("support/support_train_test.h5", "e398f49930e4efc4ecd675a72ac547f0d1ae25ccf13f6a1024cded12ea88a83e", "days", 5632, 1466, 10,
                List.of(new Part(7098, 2144, 430072, 401680), new Part(1775, 458464, 567012, 559912)),
                List.of(Column.number("Age", "years"), new Column("Sex", "", List.of("male", "female")), Column.number("Other illnesses", ""),
                        new Column("Race", "", List.of("other", "white", "black", "hispanic", "asian", "not known")), Column.flag("Diabetes"), Column.flag("Dementia"),
                        new Column("Cancer", "", List.of("metastatic", "no", "yes")), Column.number("Blood pressure", "mmHg"), Column.number("Heart rate", "/min"),
                        Column.number("Breathing rate", "/min"), Column.number("Temperature", "°C"), Column.number("Sodium", "mmol/l"),
                        Column.number("White blood cells", "10⁹/l"), Column.number("Creatinine", "mg/dl"))),
        METABRIC("metabric/metabric_IHC4_clinical_train_test.h5", "e959131973c906c7e8b1e662c81160914768156a6da145a9bfed9b9ee8bf3e72", "months", 1280, 243, 20,
                List.of(new Part(1523, 2144, 65112, 59020), new Part(381, 71204, 88492, 86968)),
                List.of(Column.number("Gene MKI67", ""), Column.number("Gene EGFR", ""), Column.number("Gene PGR", ""), Column.number("Gene ERBB2", ""),
                        Column.flag("Hormone therapy"), Column.flag("Radiotherapy"), Column.flag("Chemotherapy"), Column.flag("ER positive"), Column.number("Age", "years"))),
        FLCHAIN("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/survival/flchain.csv",
                "a96bcc58addb4c127e5012c5974aec8c7daf66123ddb104f309a78f158daa563", "days", 4096, 1024, 20, List.of(),
                List.of(Column.number("Age", "years"), new Column("Sex", "", List.of("male", "female")), Column.number("Light chain kappa", ""),
                        Column.number("Light chain lambda", ""), Column.number("Creatinine", "mg/dl"), Column.flag("MGUS"))),
        GBSG("gbsg/gbsg_cancer_train_test.h5", "bd455f4395322a8b23040c15cedbef00ad51a447d02c95f1f1d686a6b196484b", "months", 1536, 256, 20,
                List.of(new Part(1546, 2144, 53664, 47480), new Part(686, 59848, 83848, 81104)),
                List.of(Column.flag("Hormone therapy"), new Column("Tumour", "", List.of("up to 20 mm", "21 to 50 mm", "over 50 mm")), Column.flag("After menopause"),
                        Column.number("Age", "years"), Column.number("Lymph nodes with cancer", ""), Column.number("Progesterone receptor", "fmol/l"),
                        Column.number("Estrogen receptor", "fmol/l")));

        private static final String FROM = "https://raw.githubusercontent.com/jaredleekatzman/DeepSurv/master/experiments/data/";
        final String url;
        final String sha256;
        public final String unit;
        public final int training;
        final int validation;
        public final int epochs;
        final List<Part> parts;
        public final List<Column> columns;
        /** What people died from, if the study says so. */
        public final List<String> causes;

        Source(String file, String sha256, String unit, int training, int validation, int epochs, List<Part> parts, List<Column> columns) {
            this.url = file.startsWith("https:") ? file : FROM + file;
            this.sha256 = sha256;
            this.unit = unit;
            this.training = training;
            this.validation = validation;
            this.epochs = epochs;
            this.parts = parts;
            this.columns = columns;
            causes = url.endsWith("flchain.csv") ? List.of("heart and circulation", "cancer", "something else") : List.of();
        }
    }

    public final Source source;
    public final int people;
    /** As in the file. */
    public final float[] x;
    public final float[] t;
    public final int[] e;
    /** The number of the cause, beginning with 1, or 0 if nobody knows. */
    public final int[] cause;
    /** Who the networks learn from, and who they are tested with. */
    public final int[] train;
    public final int[] validation;
    public final int[] test;
    /** Columns for the networks. */
    public final int width;
    private final double[] mean;
    private final double[] deviation;

    private Study(Source source, float[] x, float[] t, int[] e, int[] cause, long seed) {
        this.source = source;
        this.x = x;
        this.t = t;
        this.e = e;
        this.cause = cause;
        people = t.length;
        int[] order = shuffled(people, seed);
        train = Arrays.copyOf(order, source.training);
        validation = Arrays.copyOfRange(order, source.training, source.training + source.validation);
        test = Arrays.copyOfRange(order, source.training + source.validation, people);
        int columns = source.columns.size();
        width = source.columns.stream().mapToInt(c -> Math.max(1, c.values().size() == 2 ? 1 : c.values().size())).sum();
        mean = new double[columns];
        deviation = new double[columns];
        for (int c = 0; c < columns; c++) {
            double sum = 0;
            for (int i : train) {
                sum += x[i * columns + c];
            }
            mean[c] = sum / train.length;
            double squares = 0;
            for (int i : train) {
                squares += Math.pow(x[i * columns + c] - mean[c], 2);
            }
            deviation[c] = Math.sqrt(squares / train.length);
        }
    }

    /** @param seed another one, and other people are for the test */
    public static Study load(Source source, long seed) throws IOException, InterruptedException {
        if (source == Source.FLCHAIN) {
            return table(source, new String(bytes(source), StandardCharsets.UTF_8), seed);
        }
        ByteBuffer file = ByteBuffer.wrap(bytes(source)).order(ByteOrder.LITTLE_ENDIAN);
        int people = source.parts.stream().mapToInt(Part::rows).sum();
        int columns = source.columns.size();
        var x = new float[people * columns];
        var t = new float[people];
        var e = new int[people];
        int row = 0;
        for (Part part : source.parts) {
            file.slice(part.x, 4 * part.rows * columns).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(x, row * columns, part.rows * columns);
            file.slice(part.t, 4 * part.rows).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(t, row, part.rows);
            file.slice(part.e, 4 * part.rows).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(e, row, part.rows);
            row += part.rows;
        }
        return new Study(source, x, t, e, new int[people], seed);
    }

    /** Those whose creatinine was measured, as in pycox. The year, and the FLC group that follows from kappa and lambda, are left out. */
    private static Study table(Source source, String csv, long seed) {
        // rownames,age,sex,sample.yr,kappa,lambda,flc.grp,creatinine,mgus,futime,death,chapter
        List<String[]> rows = csv.lines().skip(1).map(line -> line.replace("\"", "").split(",", -1)).filter(row -> !row[7].isEmpty() && !row[7].equals("NA")).toList();
        int columns = source.columns.size();
        var x = new float[rows.size() * columns];
        var t = new float[rows.size()];
        var e = new int[rows.size()];
        var cause = new int[rows.size()];
        for (int i = 0; i < t.length; i++) {
            String[] row = rows.get(i);
            float[] person = { Float.parseFloat(row[1]), row[2].equals("F") ? 1 : 0, Float.parseFloat(row[4]), Float.parseFloat(row[5]), Float.parseFloat(row[7]), Float.parseFloat(row[8]) };
            System.arraycopy(person, 0, x, i * columns, columns);
            t[i] = Float.parseFloat(row[9]);
            e[i] = Integer.parseInt(row[10]);
            cause[i] = e[i] == 0 ? 0 : row[11].equals("Circulatory") ? 1 : row[11].equals("Neoplasms") ? 2 : 3;
        }
        return new Study(source, x, t, e, cause, seed);
    }

    /** Downloaded once, and checked each time. */
    private static byte[] bytes(Source source) throws IOException, InterruptedException {
        String home = System.getenv().getOrDefault("XDG_CACHE_HOME", System.getProperty("user.home") + "/.cache");
        Path path = Path.of(home, "time-will-tell", source.url.substring(source.url.lastIndexOf('/') + 1));
        if (Files.exists(path)) {
            byte[] bytes = Files.readAllBytes(path);
            if (sha256(bytes).equals(source.sha256)) {
                return bytes;
            }
        }
        try (var client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(20)).followRedirects(HttpClient.Redirect.NORMAL).build()) {
            var answer = client.send(HttpRequest.newBuilder(URI.create(source.url)).timeout(Duration.ofSeconds(60)).build(), HttpResponse.BodyHandlers.ofByteArray());
            if (answer.statusCode() != 200 || !sha256(answer.body()).equals(source.sha256)) {
                throw new IOException("The data at " + source.url + " is not what it was (HTTP " + answer.statusCode() + ")");
            }
            Files.createDirectories(path.getParent());
            Path part = Files.createTempFile(path.getParent(), "part", "");
            Files.write(part, answer.body());
            Files.move(part, path, StandardCopyOption.REPLACE_EXISTING);
            return answer.body();
        }
    }

    private static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** The same as in reference/common.py, so that pycox gets the same people. */
    static int[] shuffled(int n, long seed) {
        var order = new int[n];
        Arrays.setAll(order, i -> i);
        long state = seed;
        for (int i = n - 1; i > 0; i--) {
            state = state * 6364136223846793005L + 1442695040888963407L;
            int j = (int) ((state >>> 33) % (i + 1));
            int swap = order[i];
            order[i] = order[j];
            order[j] = swap;
        }
        return order;
    }

    /** What the networks see of these people. */
    public float[] features(int[] who) {
        var features = new float[who.length * width];
        for (int i = 0; i < who.length; i++) {
            features(x, who[i] * source.columns.size(), features, i * width);
        }
        return features;
    }

    /** What the networks see of somebody with these values. */
    public float[] features(float[] person) {
        var features = new float[width];
        features(person, 0, features, 0);
        return features;
    }

    /** Numbers first, with a mean of 0 and a deviation of 1; then yes or no; then a column of 0 and 1 for each value of a group. */
    private void features(float[] from, int at, float[] to, int next) {
        for (int kind = 0; kind < 3; kind++) {
            for (int c = 0; c < source.columns.size(); c++) {
                int values = source.columns.get(c).values().size();
                float value = from[at + c];
                if (kind == 0 && values == 0) {
                    to[next++] = (float) ((value - mean[c]) / deviation[c]);
                } else if (kind == 1 && values == 2) {
                    to[next++] = value;
                } else if (kind == 2 && values > 2) {
                    for (int v = 0; v < values; v++) {
                        to[next++] = value == v ? 1 : 0;
                    }
                }
            }
        }
    }

    public int[] causes(int[] who) {
        return Arrays.stream(who).map(i -> cause[i]).toArray();
    }

    public float[] times(int[] who) {
        var times = new float[who.length];
        for (int i = 0; i < who.length; i++) {
            times[i] = t[who[i]];
        }
        return times;
    }

    public int[] events(int[] who) {
        return Arrays.stream(who).map(i -> e[i]).toArray();
    }
}
