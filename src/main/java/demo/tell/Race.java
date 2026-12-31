package demo.tell;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import ai.beestream.jitnn.Backend;
import ai.beestream.jitnn.JitnnRuntime;
import demo.tell.survival.Causes;
import demo.tell.survival.Curves;
import demo.tell.survival.Method;
import demo.tell.survival.Scores;
import demo.tell.survival.Study;
import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import org.jboss.logging.Logger;

/** One thread with all nine methods. They take turns: a few batches, then a look at how good the curves are for people whom they do not learn from. One race for all pages. */
@ApplicationScoped
public class Race {

    private static final Logger LOG = Logger.getLogger("Race");
    /** Batches of 256 people between two looks. */
    private static final int BATCHES = 4;
    /** Times in a curve of Cox; the others have about as many. */
    private static final int TIMES = 250;
    /** Times that the page gets of each curve. */
    private static final int DRAWN = 120;

    /** What a page hears. */
    interface Page {
        void hear(Object news);

        void hear(byte[] news);
    }

    public record Status(boolean ready, String problem, String device, String study, boolean racing) {
    }

    public record Turn(String type, int method, double progress, double concordance, double brier, double surprise, float[] wrong, double learnMillis) {
    }

    /** How wrong somebody is who says the same of everybody. */
    public record Everybody(double[] times, float[] wrong, double brier, double surprise) {
    }

    /** @param concordance for each cause */
    public record CauseTurn(String type, double progress, double[] concordance) {
    }

    /** @param from for each cause, the chance to have died from it; null if the study does not know the causes */
    public record Person(String type, int number, double[] times, float[][] alive, float[][] from) {
    }

    private record Question(int number, float[] person) {
    }

    private final Map<Page, Question> questions = new ConcurrentHashMap<>();
    private final List<Page> pages = new java.util.concurrent.CopyOnWriteArrayList<>();
    private final List<Method> methods = new ArrayList<>();
    /** Null if the study does not know the causes. */
    private Causes causes;
    private volatile CauseTurn lastCauses;
    private volatile Status status = new Status(false, "", "", "", false);
    private volatile Study study;
    private volatile Everybody everybody;
    private volatile Study.Source wanted = Study.Source.SUPPORT;
    private volatile int shown = Method.Kind.DEEP_HIT.ordinal();
    private volatile boolean go;
    private volatile boolean moved;
    private volatile boolean visited;
    private volatile long gpuMillis;
    private volatile boolean open = true;
    private Turn[] last = {};
    private long seed;
    private Thread thread;

    void start(@Observes StartupEvent event) {
        thread = Thread.ofPlatform().name("race").daemon().start(() -> {
            try {
                run();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) { // TornadoVM reports a missing GPU as an Error
                LOG.error("the race is over", e);
                status = new Status(false, String.valueOf(e.getMessage()), "", "", false);
                tell(status);
            }
        });
    }

    void stop(@Observes ShutdownEvent event) throws InterruptedException {
        open = false;
        if (thread != null) {
            thread.join(3000);
        }
    }

    private void run() throws Exception {
        JitnnRuntime.reservePlans(256);
        String device = JitnnRuntime.backend() != Backend.TORNADO ? "CPU, slowly: jitNN found no GPU" : JitnnRuntime.onMetal() ? "GPU (Metal)" : JitnnRuntime.onCuda() ? "GPU (CUDA)" : "GPU";
        while (open) {
            if (study == null || study.source != wanted) {
                Study.Source source = wanted;
                status = new Status(false, "", device, source.name(), false);
                tell(status);
                everybody = null;
                study = Study.load(source, 0);
                int[] test = study.test;
                Scores.Score same = Scores.of(Scores.sameForAll(study.times(study.train), study.events(study.train), test.length), study.times(test), study.events(test));
                everybody = new Everybody(same.times(), same.wrong(), same.brier(), same.surprise());
                fresh();
                for (Method method : methods) { // compiles everything for the GPU; later turns replay it
                    method.learn();
                    look(method, 0);
                }
                if (causes != null) {
                    causes.learn();
                    look(0);
                }
                people(new float[study.source.columns.size()]);
                fresh();
                begin();
                if (gpuMillis == 0) {
                    gpuMillis = Start.millis();
                    LOG.infof("nine networks are on the %s, %d ms after the start", device, gpuMillis);
                }
                status = new Status(true, "", device, source.name(), false);
                tell(status);
            }
            if (go) {
                go = false;
                fresh();
                begin();
                status = new Status(true, "", device, study.source.name(), true);
                tell(status);
                race();
                status = new Status(true, "", device, study.source.name(), false);
                tell(status);
            }
            answer();
            Thread.sleep(5);
        }
        close();
    }

    private void close() {
        methods.forEach(Method::close);
        methods.clear();
        if (causes != null) {
            causes.close();
            causes = null;
        }
    }

    private void fresh() {
        close();
        for (Method.Kind kind : Method.Kind.values()) {
            methods.add(new Method(kind, study, seed));
        }
        causes = study.source.causes.isEmpty() ? null : new Causes(study, seed);
        lastCauses = null;
        seed++;
        last = new Turn[methods.size()];
    }

    private void begin() {
        for (Method method : methods) {
            tell(look(method, 0));
        }
        if (causes != null) {
            tell(look(0));
        }
        places();
    }

    private void race() {
        int epochs = study.source.epochs;
        int racing = methods.size();
        int looks = 0; // of the network with the causes
        var done = new int[racing];
        while (racing > 0 && open && !go && study.source == wanted) {
            for (int m = 0; m < methods.size(); m++) {
                Method method = methods.get(m);
                if (done[m] == epochs) {
                    continue;
                }
                long start = System.nanoTime();
                for (int batches = BATCHES; batches > 0 && done[m] < epochs; ) {
                    batches -= method.learnSome(batches);
                    if (method.atEnd()) {
                        done[m]++;
                    }
                }
                double millis = (last[m].learnMillis() * 1e6 + System.nanoTime() - start) / 1e6;
                if (done[m] == epochs) {
                    racing--;
                }
                tell(look(method, millis, Math.min(1, (done[m] + (method.atEnd() ? 0 : method.seen())) / epochs)));
                if (m == shown) {
                    places();
                }
                answer();
            }
            if (causes != null && looks < Causes.EPOCHS) {
                boolean end = false;
                for (int batches = BATCHES; batches > 0 && !end; batches--) {
                    end = causes.learnSome();
                }
                looks += end ? 1 : 0;
                tell(look((looks + (end ? 0 : causes.seen())) / Causes.EPOCHS));
            }
        }
    }

    private CauseTurn look(double progress) {
        return lastCauses = new CauseTurn("causes", progress, causes.concordance(study.test));
    }

    private Turn look(Method method, double progress) {
        return look(method, 0, progress);
    }

    /** How good is it for the people of the test? */
    private Turn look(Method method, double millis, double progress) {
        Curves curves = method.curves(study.features(study.test), TIMES);
        Scores.Score score = Scores.of(curves, study.times(study.test), study.events(study.test));
        int number = method.kind.ordinal();
        return last[number] = new Turn("turn", number, progress, score.concordance(), score.brier(), score.surprise(), score.wrong(), millis);
    }

    /** Orders everybody by how long the chosen method expects them to live. */
    private void places() {
        moved = false;
        int number = shown;
        float[] times = study.t;
        float end = 0;
        for (float time : times) {
            end = Math.max(end, time);
        }
        var all = new int[study.people];
        Arrays.setAll(all, i -> i);
        float[] expected = methods.get(number).curves(study.features(all), 60).expected(end);
        int[] order = Arrays.stream(all).boxed().sorted((a, b) -> Float.compare(expected[a], expected[b])).mapToInt(Integer::intValue).toArray();
        var news = ByteBuffer.allocate(2 + 2 * order.length).order(ByteOrder.LITTLE_ENDIAN).putShort((short) number);
        for (int place = 0; place < order.length; place++) {
            news.putShort(2 + 2 * order[place], (short) (65535L * place / (order.length - 1)));
        }
        pages.forEach(page -> page.hear(news.array()));
    }

    /** The curves that pages have asked for. */
    private void answer() {
        if (moved) {
            places();
        }
        for (Page page : questions.keySet()) {
            Question question = questions.remove(page);
            if (question != null && question.person.length == study.source.columns.size()) {
                Person person = people(question.person);
                page.hear(new Person("person", question.number, person.times, person.alive, person.from));
            }
        }
    }

    private Person people(float[] values) {
        float end = 0;
        for (float time : study.t) {
            end = Math.max(end, time);
        }
        var times = new double[DRAWN];
        for (int i = 0; i < DRAWN; i++) {
            times[i] = (double) end * i / (DRAWN - 1);
        }
        float[] features = study.features(values);
        var alive = new float[methods.size()][];
        for (Method method : methods) {
            alive[method.kind.ordinal()] = method.curves(features, TIMES).at(times);
        }
        return new Person("person", 0, times, alive, causes == null ? null : causes.chances(features, times));
    }

    private void tell(Object news) {
        pages.forEach(page -> page.hear(news));
    }

    void watch(Page page) {
        if (!visited) { // the first page finds something going on
            visited = true;
            go = true;
        }
        pages.add(page);
        page.hear(status);
        for (Turn turn : last) {
            if (turn != null) {
                page.hear(turn);
            }
        }
        if (lastCauses != null) {
            page.hear(lastCauses);
        }
        moved = true;
    }

    void leave(Page page) {
        pages.remove(page);
        questions.remove(page);
    }

    void learn() {
        go = true;
    }

    void choose(Study.Source source) {
        wanted = source;
    }

    void show(int method) {
        shown = Math.clamp(method, 0, Method.Kind.values().length - 1);
        moved = true;
    }

    void ask(Page page, int number, float[] person) {
        questions.put(page, new Question(number, person));
    }

    Study study() {
        return study;
    }

    /** Null while a study is loading. */
    Everybody everybody() {
        return everybody;
    }

    Status status() {
        return status;
    }

    /** From the start of the JVM until all nine have learned a step; 0 until then. */
    long gpuMillis() {
        return gpuMillis;
    }
}
