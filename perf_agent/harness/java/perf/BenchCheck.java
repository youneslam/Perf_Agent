package perf;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Correctness check without hand-written tests. This is perf-agent's test_cmd.
 *
 * Usage: BenchCheck record|verify <bench> <cases file> <data dir>
 *
 * The cases file has one "<input> <query>" per line (# starts a comment); the input is a path
 * relative to the data dir. Expected outputs live in <data dir>/expected/<bench>/.
 *
 * record: run every case on the reference version and save its canonical output.
 * verify: run every case and compare with the saved output; exit 1 on any difference.
 * Each input gets a fresh Benchmark instance; each case is run twice and must give the same result.
 */
public final class BenchCheck {

    private BenchCheck() {
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 4 || !(args[0].equals("record") || args[0].equals("verify"))) {
            System.err.println("usage: BenchCheck record|verify <bench> <cases file> <data dir>");
            System.exit(64);
            return;
        }
        boolean record = args[0].equals("record");
        String benchName = args[1];
        Path dataDir = Path.of(args[3]);
        Map<String, List<String>> cases = readCases(Path.of(args[2]));
        Path expectedDir = dataDir.resolve("expected").resolve(simpleName(benchName));
        if (record) {
            Files.createDirectories(expectedDir);
        }

        int total = 0;
        int failed = 0;
        for (Map.Entry<String, List<String>> entry : cases.entrySet()) {
            String input = entry.getKey();
            Benchmark bench;
            try {
                bench = Benches.create(benchName);
                bench.setup(dataDir.resolve(input).toString());
            } catch (Throwable t) {
                total += entry.getValue().size();
                failed += entry.getValue().size();
                System.out.println("FAIL " + input + ": setup failed: " + Benches.describe(t));
                continue;
            }
            for (String query : entry.getValue()) {
                total++;
                String label = input + " " + query;
                Path file = expectedDir.resolve(fileName(input, query));
                String problem;
                try {
                    String actual = Canonical.of(bench.run(query), bench.orderMatters());
                    String again = Canonical.of(bench.run(query), bench.orderMatters());
                    if (!again.equals(actual)) {
                        problem = "run() is not repeatable: the second call returned a different result";
                    } else if (record) {
                        Files.writeString(file, actual + "\n", StandardCharsets.UTF_8);
                        System.out.println("recorded " + label + " (" + lineCount(actual) + " lines)");
                        continue;
                    } else {
                        problem = compare(file, actual);
                    }
                } catch (Throwable t) {
                    problem = "run() failed: " + Benches.describe(t);
                }
                if (problem == null) {
                    System.out.println("ok   " + label);
                } else {
                    failed++;
                    System.out.println("FAIL " + label + ": " + problem);
                }
            }
        }

        System.out.println((total - failed) + "/" + total + " cases "
                + (record ? "recorded" : "match the expected output"));
        System.exit(failed == 0 ? 0 : 1);
    }

    /** Null if the output matches the recorded one, else a short description of the first difference. */
    private static String compare(Path file, String actual) throws IOException {
        if (!Files.isRegularFile(file)) {
            return "no expected output at " + file + " (run 'record' on the reference version first)";
        }
        String expected = Files.readString(file, StandardCharsets.UTF_8).stripTrailing();
        if (expected.equals(actual)) {
            return null;
        }
        String[] want = expected.split("\n", -1);
        String[] got = actual.split("\n", -1);
        int line = 0;
        while (line < want.length && line < got.length && want[line].equals(got[line])) {
            line++;
        }
        String wantLine = line < want.length ? want[line] : "<end of output>";
        String gotLine = line < got.length ? got[line] : "<end of output>";
        return "differs at line " + (line + 1) + ": expected '" + wantLine + "', got '" + gotLine
                + "' (" + want.length + " expected lines, " + got.length + " actual)";
    }

    /** Cases grouped by input, in file order, so each input is loaded once. */
    private static Map<String, List<String>> readCases(Path file) throws IOException {
        Map<String, List<String>> cases = new LinkedHashMap<>();
        for (String raw : Files.readAllLines(file, StandardCharsets.UTF_8)) {
            String line = raw.strip();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            String[] parts = line.split("\\s+");
            if (parts.length != 2) {
                throw new IllegalArgumentException("bad case line (expected '<input> <query>'): " + raw);
            }
            cases.computeIfAbsent(parts[0], k -> new ArrayList<>()).add(parts[1]);
        }
        if (cases.isEmpty()) {
            throw new IllegalArgumentException("no case in " + file);
        }
        return cases;
    }

    private static String fileName(String input, String query) {
        return (input + "__" + query).replaceAll("[^A-Za-z0-9._-]", "_") + ".txt";
    }

    private static String simpleName(String benchName) {
        return benchName.substring(benchName.lastIndexOf('.') + 1);
    }

    private static int lineCount(String text) {
        return text.split("\n", -1).length;
    }
}
