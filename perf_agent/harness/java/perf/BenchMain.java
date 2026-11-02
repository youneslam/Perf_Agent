package perf;

/**
 * Times one (input, query) case. This is perf-agent's run_cmd.
 *
 * Usage: BenchMain <bench> <input> <query> [--warmup-ms 1000]
 *
 * 1. setup(input), not timed;
 * 2. warmup: run(query) is called again and again for --warmup-ms, so the JIT has compiled
 *    the code (at least one call, even with a tiny warmup);
 * 3. the first call after the warmup is timed: that time is the measurement;
 * 4. its result must equal the result of the first warmup call, otherwise exit 3.
 *
 * Prints the canonical result of the timed call, then "#TIME_NS <ns>".
 * Exit codes: 0 ok, 2 setup failed, 3 run() not repeatable, 4 run() failed, 64 bad arguments.
 */
public final class BenchMain {

    /** Warmup results are stored here so the JIT cannot drop the work as unused. */
    static volatile Object sink;

    private BenchMain() {
    }

    public static void main(String[] args) {
        Options options;
        try {
            options = Options.parse(args);
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            System.err.println("usage: BenchMain <bench> <input> <query> [--warmup-ms N]");
            System.exit(64);
            return;
        }

        Benchmark bench;
        try {
            bench = Benches.create(options.bench);
            bench.setup(options.input);
        } catch (Throwable t) {
            System.err.println("setup failed for " + options.input + ": " + Benches.describe(t));
            System.exit(2);
            return;
        }

        try {
            String expected = Canonical.of(warmup(bench, options), bench.orderMatters());

            long start = System.nanoTime();
            Object result = bench.run(options.query);
            long elapsed = System.nanoTime() - start;

            String actual = Canonical.of(result, bench.orderMatters());
            if (!actual.equals(expected)) {
                System.err.println("run(" + options.query + ") is not repeatable:"
                        + " the timed call returned a different result than the first call");
                System.exit(3);
                return;
            }
            System.out.println(actual);
            System.out.println("#TIME_NS " + Math.max(1, elapsed));
        } catch (Throwable t) {
            System.err.println("run(" + options.query + ") failed: " + Benches.describe(t));
            System.exit(4);
        }
    }

    /** Call run(query) until the warmup time is over; return the result of the first call. */
    private static Object warmup(Benchmark bench, Options options) {
        Object first = bench.run(options.query);
        long end = System.nanoTime() + options.warmupMs * 1_000_000L;
        while (System.nanoTime() < end) {
            sink = bench.run(options.query);
        }
        return first;
    }

    private record Options(String bench, String input, String query, long warmupMs) {

        static Options parse(String[] args) {
            if (args.length < 3) {
                throw new IllegalArgumentException("expected <bench> <input> <query>");
            }
            long warmupMs = 1000;
            for (int i = 3; i < args.length; i += 2) {
                if (i + 1 >= args.length) {
                    throw new IllegalArgumentException("missing value for " + args[i]);
                }
                if (!args[i].equals("--warmup-ms")) {
                    throw new IllegalArgumentException("unknown option " + args[i]);
                }
                try {
                    warmupMs = Long.parseLong(args[i + 1]);
                } catch (NumberFormatException e) {
                    warmupMs = -1;
                }
                if (warmupMs < 0) {
                    throw new IllegalArgumentException("--warmup-ms must be 0 or more, got " + args[i + 1]);
                }
            }
            return new Options(args[0], args[1], args[2], warmupMs);
        }
    }
}
