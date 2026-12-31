package demo.tell.survival;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Tensor;

/** What the nine methods learn from. They are those of pycox, by Haavard Kvamme; the tests compare values and gradients with it. A row for each person, a column for each piece of time. */
final class Losses {

    private static final float LITTLE = 1e-7f;

    private Losses() {
    }

    // tag::losses[]
    /** Each piece of time asks: did it happen now? @param now 1 where it did @param until 1 up to when somebody was last seen */
    static Tensor logisticHazard(Tensor said, Tensor now, Tensor until) {
        return F.binaryCrossEntropyWithLogits(said, now, F.Reduction.NONE).mul(until).sum().mul(1f / said.dim(0));
    }

    /** One chance for each piece of time, and one for later. @param at 1 where somebody was last seen @param event 1 if it was then */
    static Tensor pmf(Tensor said, Tensor at, Tensor event) {
        Tensor all = Tensor.cat(1, said, Tensor.zeros(said.dim(0), 1)); // the last is for later
        Tensor highest = all.max(1, true);
        Tensor parts = all.sub(highest).exp();
        Tensor sum = parts.sum(1, true);
        Tensor then = all.mul(at).sum(1, true).sub(highest).mul(event);
        Tensor later = at.cumsum(1).sub(at);
        Tensor after = parts.mul(later).sum(1, true).add(LITTLE).log().mul(event.neg().add(1));
        return then.add(after).sub(sum.add(LITTLE).log()).mean().neg();
    }

    /** The same, but what is said of a piece of time counts for all before it too. @param before 1 on and below the diagonal */
    static Tensor mtlr(Tensor said, Tensor at, Tensor event, Tensor before) {
        return pmf(said.matmul(before), at, event);
    }

    /** The same, and who dies first should have the higher chance by then. @param pairs 1 where the row died before the column */
    static Tensor deepHit(Tensor said, Tensor at, Tensor event, Tensor pairs) {
        Tensor chance = Tensor.cat(1, said, Tensor.zeros(said.dim(0), 1)).softmax().cumsum(1);
        Tensor others = at.matmul(chance, false, true); // row: at the time of the one, column: the chance of the other
        Tensor lead = chance.mul(at).sum(1, true).sub(others);
        Tensor ranking = pairs.mul(lead.mul(-1 / 0.1f).exp()).mean();
        return pmf(said, at, event).mul(0.2f).add(ranking.mul(0.8f));
    }

    /** Each piece of time asks: are they still alive? @param alive 1 where they were @param known 1 where we know */
    static Tensor bceSurv(Tensor said, Tensor alive, Tensor known) {
        return F.binaryCrossEntropyWithLogits(said, alive, F.Reduction.NONE).mul(known).mean();
    }

    /** A constant danger in each piece of time. @param now 1 where it happened @param passed how much of each piece somebody lived through */
    static Tensor pcHazard(Tensor said, Tensor now, Tensor passed) {
        Tensor danger = said.clamp(-80, 1e30f).softplus();
        return danger.mul(passed).sub(danger.log().mul(now)).sum().mul(1f / said.dim(0));
    }

    /** One number for each person: of all who were still there, why this one? @param said longest time first @param share 1 / events for each event */
    static Tensor coxPh(Tensor said, Tensor share) {
        Tensor highest = said.max(0, true);
        Tensor there = said.sub(highest).exp().cumsum(0).add(LITTLE).log().add(highest);
        return there.sub(said).mul(share).sum();
    }

    /** The same, against one other who was still there. */
    static Tensor coxCc(Tensor died, Tensor other) {
        return other.sub(died).softplus().mean();
    }

    /** DeepHit with several causes: a column for each cause in each piece of time. @param possible 1 for all that can be true of somebody @param until 1 for the cause of somebody, up to when it was */
    static Tensor causes(Tensor said, Tensor possible, Tensor until, Tensor pairs) {
        Tensor chance = Tensor.cat(1, said, Tensor.zeros(said.dim(0), 1)).softmax();
        Tensor likely = chance.mul(possible).sum(1, true).add(LITTLE).log().mean().neg();
        Tensor others = until.matmul(chance, false, true); // row: the time and the cause of the one, column: the chance of the other
        Tensor lead = chance.mul(until).sum(1, true).sub(others);
        Tensor ranking = pairs.mul(lead.mul(-1 / 0.1f).exp()).mean();
        return likely.mul(0.2f).add(ranking.mul(0.8f));
    }
    // end::losses[]
}
