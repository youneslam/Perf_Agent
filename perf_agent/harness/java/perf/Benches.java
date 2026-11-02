package perf;

/** Creates a Benchmark from its class name: a full name, or a simple name inside perf.benches. */
final class Benches {

    static final String DEFAULT_PACKAGE = "perf.benches.";

    private Benches() {
    }

    static Benchmark create(String name) throws ReflectiveOperationException {
        Class<?> type;
        try {
            type = Class.forName(name);
        } catch (ClassNotFoundException e) {
            if (name.contains(".")) {
                throw e;
            }
            type = Class.forName(DEFAULT_PACKAGE + name);
        }
        if (!Benchmark.class.isAssignableFrom(type)) {
            throw new IllegalArgumentException(type.getName() + " does not implement perf.Benchmark");
        }
        return (Benchmark) type.getDeclaredConstructor().newInstance();
    }

    /** Message of the real cause, without reflection wrappers. */
    static String describe(Throwable t) {
        Throwable cause = t;
        while (cause.getCause() != null
                && (cause instanceof java.lang.reflect.InvocationTargetException
                        || cause instanceof ExceptionInInitializerError)) {
            cause = cause.getCause();
        }
        return String.valueOf(cause);
    }
}
