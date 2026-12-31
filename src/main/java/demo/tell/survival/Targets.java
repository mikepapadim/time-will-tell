package demo.tell.survival;

/** What happened to some people, as the losses want it. What a, b and c are depends on the method, see {@link Losses}. */
final class Targets {

    final int people;
    final int pieces;
    final float[] a;
    final float[] b;
    final float[] c;

    private Targets(int people, int pieces, float[] a, float[] b, float[] c) {
        this.people = people;
        this.pieces = pieces;
        this.a = a;
        this.b = b;
        this.c = c;
    }

    static Targets of(Method.Kind kind, Labels labels, float[] t, int[] e, int pieces) {
        var piece = new int[t.length];
        var part = new float[t.length];
        var event = new float[t.length];
        for (int i = 0; i < t.length; i++) {
            boolean constant = kind == Method.Kind.PC_HAZARD;
            piece[i] = constant ? labels.piece(t[i]) : labels.discrete(t[i], e[i]);
            part[i] = constant ? (float) labels.fraction(t[i]) : 0;
            event[i] = constant && t[i] <= 0 ? 0 : e[i]; // dead at time 0: no time in which it could have happened
        }
        return of(kind, piece, event, part, pieces);
    }

    /** @param piece where each was last seen @param part how much of that piece had passed; only for constant pieces */
    static Targets of(Method.Kind kind, int[] piece, float[] event, float[] part, int pieces) {
        int n = piece.length;
        boolean chances = kind == Method.Kind.PMF || kind == Method.Kind.MTLR || kind == Method.Kind.DEEP_HIT;
        int columns = chances ? pieces + 1 : pieces;
        var a = new float[n * columns];
        var b = chances ? event.clone() : new float[n * columns];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < columns; j++) {
                int at = i * columns + j;
                switch (kind) {
                    case LOGISTIC_HAZARD -> {
                        a[at] = j == piece[i] ? event[i] : 0;
                        b[at] = j <= piece[i] ? 1 : 0;
                    }
                    case PC_HAZARD -> {
                        a[at] = j == piece[i] ? event[i] : 0;
                        b[at] = j < piece[i] ? 1 : j == piece[i] ? part[i] : 0;
                    }
                    case BCE_SURV -> {
                        a[at] = j < piece[i] ? 1 : 0;
                        b[at] = j < piece[i] ? 1 : event[i];
                    }
                    default -> a[at] = j == piece[i] ? 1 : 0;
                }
            }
        }
        float[] c = null;
        if (kind == Method.Kind.MTLR) {
            c = new float[pieces * pieces];
            for (int i = 0; i < pieces; i++) {
                for (int j = 0; j <= i; j++) {
                    c[i * pieces + j] = 1;
                }
            }
        } else if (kind == Method.Kind.DEEP_HIT) {
            c = new float[n * n];
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    c[i * n + j] = event[i] == 1 && (piece[i] < piece[j] || piece[i] == piece[j] && event[j] == 0) ? 1 : 0;
                }
            }
        }
        return new Targets(n, pieces, a, b, c);
    }
}
