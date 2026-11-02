import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;

/**
 * Clean build of the client project's own code. This is perf-agent's build_cmd.
 *
 * Run as a single-file program from the version folder:
 *     java <harness>/Build.java [--release 17] [--out out] <source folder>...
 * e.g. java {harness}/Build.java --release 17 src test
 *
 * Compiles every .java file under the given folders with the JDK's own compiler (no Maven, no
 * shell, no wildcards), into an emptied output folder. Only the client's code is compiled here;
 * the harness and the adapters are compiled separately by perf-agent.
 * Exit codes: 0 ok, 1 compilation failed, 2 not a JDK or nothing to compile, 64 bad arguments.
 */
public class Build {

    public static void main(String[] args) throws IOException {
        String release = "17";
        Path out = Path.of("out");
        List<Path> roots = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            if (args[i].equals("--release") || args[i].equals("--out")) {
                if (i + 1 >= args.length) {
                    usage("missing value for " + args[i]);
                }
                if (args[i].equals("--release")) {
                    release = args[++i];
                } else {
                    out = Path.of(args[++i]);
                }
            } else if (args[i].startsWith("--")) {
                usage("unknown option " + args[i]);
            } else {
                roots.add(Path.of(args[i]));
            }
        }
        if (roots.isEmpty()) {
            usage("give at least one source folder, e.g. src");
        }

        JavaCompiler compiler = ToolProvider.getSystemJavaCompiler();
        if (compiler == null) {
            System.err.println("no Java compiler: run this with a JDK, not a JRE");
            System.exit(2);
        }

        List<String> sources = collectSources(roots);
        if (sources.isEmpty()) {
            System.err.println("no .java file under " + roots);
            System.exit(2);
        }

        deleteTree(out);
        List<String> options = new ArrayList<>(List.of(
                "--release", release, "-encoding", "UTF-8", "-proc:none", "-d", out.toString()));
        options.addAll(sources);
        int status = compiler.run(null, null, null, options.toArray(new String[0]));
        if (status != 0) {
            System.err.println("BUILD FAILED");
            System.exit(1);
        }
        System.out.println("BUILD OK: " + sources.size() + " files compiled into " + out);
    }

    /** Every .java file under the given folders, sorted so the order never changes. */
    static List<String> collectSources(List<Path> roots) throws IOException {
        List<String> sources = new ArrayList<>();
        for (Path root : roots) {
            if (!Files.isDirectory(root)) {
                System.err.println("source folder not found: " + root.toAbsolutePath());
                System.exit(2);
            }
            try (Stream<Path> files = Files.walk(root)) {
                files.filter(p -> p.toString().endsWith(".java")).sorted()
                        .forEach(p -> sources.add(p.toString()));
            }
        }
        return sources;
    }

    // Start from an empty output folder so no class from an older version survives.
    static void deleteTree(Path dir) throws IOException {
        if (!Files.exists(dir)) {
            return;
        }
        try (Stream<Path> paths = Files.walk(dir)) {
            for (Path p : paths.sorted(Comparator.reverseOrder()).toList()) {
                Files.delete(p);
            }
        }
    }

    static void usage(String problem) {
        System.err.println(problem);
        System.err.println("usage: java Build.java [--release N] [--out DIR] <source folder>...");
        System.exit(64);
    }
}
