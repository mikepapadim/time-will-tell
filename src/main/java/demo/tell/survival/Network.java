package demo.tell.survival;

import java.util.SplittableRandom;

import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.BatchNorm2d;
import ai.beestream.jitnn.nn.Dropout;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;

/** The same small network for all nine: two layers of 32, as MLPVanilla of torchtuples. */
final class Network extends Module {

    private static final int WIDTH = 32;

    private final Linear first;
    private final Linear second;
    private final Linear last;
    private final BatchNorm2d firstNorm = child(new BatchNorm2d(WIDTH));
    private final BatchNorm2d secondNorm = child(new BatchNorm2d(WIDTH));
    private final Dropout firstDropout;
    private final Dropout secondDropout;

    Network(int inputs, int outputs, boolean bias, long seed) {
        first = child(new Linear(inputs, WIDTH, seed));
        second = child(new Linear(WIDTH, WIDTH, seed + 1));
        last = child(new Linear(WIDTH, outputs, bias, seed + 2));
        firstDropout = child(new Dropout(0.1f, seed + 3));
        secondDropout = child(new Dropout(0.1f, seed + 4));
        var random = new SplittableRandom(seed);
        kaiming(first.weight(), inputs, random);
        kaiming(second.weight(), WIDTH, random);
    }

    private static void kaiming(Tensor weight, int inputs, SplittableRandom random) {
        var values = new float[weight.numel()];
        for (int i = 0; i < values.length; i++) {
            values[i] = (float) random.nextGaussian(0, Math.sqrt(2.0 / inputs));
        }
        weight.copyFrom(values);
    }

    @Override
    public Tensor forward(Tensor people) {
        Tensor x = firstDropout.forward(norm(firstNorm, first.forward(people).relu()));
        x = secondDropout.forward(norm(secondNorm, second.forward(x).relu()));
        return last.forward(x);
    }

    private static Tensor norm(BatchNorm2d norm, Tensor x) {
        int rows = x.dim(0);
        return norm.forward(x.reshape(rows, WIDTH, 1, 1)).reshape(rows, WIDTH);
    }

    /** What it says of these people, without learning. */
    float[] say(Tensor people) {
        train(false);
        try {
            return Grad.inference(() -> forward(people)).toFloatArray();
        } finally {
            train(true);
        }
    }
}
