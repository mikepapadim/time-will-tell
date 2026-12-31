package demo.tell;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import demo.tell.survival.Study;
import io.quarkus.websockets.next.OnClose;
import io.quarkus.websockets.next.OnOpen;
import io.quarkus.websockets.next.OnTextMessage;
import io.quarkus.websockets.next.WebSocket;
import io.quarkus.websockets.next.WebSocketConnection;
import io.vertx.core.buffer.Buffer;
import jakarta.inject.Inject;
import tools.jackson.databind.ObjectMapper;

/** Wishes in, news out. */
@WebSocket(path = "/race")
public class RaceSocket {

    private static final Map<String, Race.Page> PAGES = new ConcurrentHashMap<>();

    /** What a page may want; the rest is null. */
    public record Wish(Boolean learn, String study, Integer show, Integer number, float[] person) {
    }

    @Inject
    Race race;

    @Inject
    ObjectMapper json;

    @OnOpen
    void open(WebSocketConnection connection) {
        var page = new Race.Page() {
            @Override
            public void hear(Object news) {
                connection.sendText(json.writeValueAsString(news)).subscribe().with(done -> { }, failed -> { });
            }

            @Override
            public void hear(byte[] news) {
                connection.sendBinary(Buffer.buffer(news)).subscribe().with(done -> { }, failed -> { });
            }
        };
        PAGES.put(connection.id(), page);
        race.watch(page);
    }

    @OnClose
    void close(WebSocketConnection connection) {
        var page = PAGES.remove(connection.id());
        if (page != null) {
            race.leave(page);
        }
    }

    @OnTextMessage
    void wish(String message, WebSocketConnection connection) {
        Wish wish;
        try {
            wish = json.readValue(message, Wish.class);
            if (wish.study != null) {
                race.choose(Study.Source.valueOf(wish.study));
            }
        } catch (RuntimeException e) {
            return; // not a wish
        }
        if (Boolean.TRUE.equals(wish.learn)) {
            race.learn();
        }
        if (wish.show != null) {
            race.show(wish.show);
        }
        if (wish.person != null && wish.number != null) {
            race.ask(PAGES.get(connection.id()), wish.number, wish.person);
        }
    }
}
