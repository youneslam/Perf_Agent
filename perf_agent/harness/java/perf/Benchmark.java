package perf;

/**
 * Adapter between the harness and the class being optimized.
 *
 * One small implementation per class (see perf.benches.GraphBench). The harness creates it
 * with the no-arg constructor, calls setup once per input, then calls run many times.
 */
public interface Benchmark {

    /** Load the input (usually a data file path). Not timed. */
    void setup(String input) throws Exception;

    /** The call to speed up. Timed by BenchMain; its result is checked by BenchCheck. */
    Object run(String query);

    /** False when the result is a collection whose order carries no meaning: it is sorted before comparing. */
    default boolean orderMatters() {
        return true;
    }
}
