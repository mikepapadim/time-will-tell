package demo.tell;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import demo.tell.survival.Method;
import demo.tell.survival.Study;
import io.quarkus.runtime.Quarkus;
import io.quarkus.runtime.StartupEvent;
import jakarta.enterprise.event.Observes;
import jakarta.inject.Inject;
import jakarta.ws.rs.GET;
import jakarta.ws.rs.Path;
import jakarta.ws.rs.ServiceUnavailableException;
import org.eclipse.microprofile.config.inject.ConfigProperty;
import org.jboss.logging.Logger;

@Path("/api")
public class RaceApi {

    public record Server(String version, int java, long pid, long startMillis, long gpuMillis, boolean aotCache) {
    }

    public record MethodInfo(String title, String idea) {
    }

    /** @param x a row for each person @param test the numbers of those whom nobody learns from */
    public record People(String name, String unit, List<Study.Column> columns, float[] x, float[] t, int[] e, List<String> causes, int[] cause, int[] test, int learnedFrom, Race.Everybody everybody) {
    }

    private static volatile long startMillis;

    @Inject
    Race race;

    @ConfigProperty(name = "quarkus.http.port")
    int port;

    void started(@Observes StartupEvent event) {
        startMillis = Start.millis();
        var log = Logger.getLogger("Quarkus");
        log.infof("Quarkus %s is running on Java %d, started in %d ms", server().version(), server().java(), startMillis);
        log.infof("open http://localhost:%d", port);
    }

    @GET
    @Path("/server")
    public Server server() {
        return new Server(Quarkus.class.getPackage().getImplementationVersion(), Runtime.version().feature(), ProcessHandle.current().pid(), startMillis, race.gpuMillis(), Start.AOT_CACHE);
    }

    @GET
    @Path("/status")
    public Race.Status status() {
        return race.status();
    }

    @GET
    @Path("/methods")
    public List<MethodInfo> methods() {
        return Arrays.stream(Method.Kind.values()).map(kind -> new MethodInfo(kind.title, kind.idea)).toList();
    }

    @GET
    @Path("/people")
    public People people() {
        Race.Everybody everybody = race.everybody();
        Study study = race.study();
        if (study == null || everybody == null) {
            throw new ServiceUnavailableException(1L);
        }
        return new People(study.source.name(), study.source.unit, study.source.columns, study.x, study.t, study.e, study.source.causes, study.cause, study.test, study.train.length, everybody);
    }

    /** The code that the page shows. */
    @GET
    @Path("/code")
    public Map<String, String> code() throws IOException {
        return Map.of("losses", source("Losses", "losses"), "scores", source("Scores", "scores"));
    }

    /** The part of a source file between two marks. */
    private static String source(String file, String part) throws IOException {
        try (var in = RaceApi.class.getResourceAsStream("/code/" + file + ".java")) {
            String source = new String(in.readAllBytes(), StandardCharsets.UTF_8);
            source = source.substring(source.indexOf('\n', source.indexOf("// tag::" + part)) + 1, source.indexOf("// end::" + part));
            return source.stripTrailing().stripIndent();
        }
    }
}
