package perf;

import java.lang.reflect.Array;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/**
 * Turns a result into stable text, so two runs (or two versions) can be compared line by line.
 *
 * Collections and arrays print "size n" then one element per line; maps print "map n" then
 * "key=value" lines. When the order does not matter the lines are sorted. Elements are printed
 * with String.valueOf, with backslashes and line breaks escaped.
 */
public final class Canonical {

    private Canonical() {
    }

    public static String of(Object value, boolean orderMatters) {
        if (value == null) {
            return "null";
        }
        if (value instanceof Map<?, ?> map) {
            List<String> lines = new ArrayList<>(map.size());
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                lines.add(scalar(entry.getKey()) + "=" + scalar(entry.getValue()));
            }
            return block("map", lines, orderMatters);
        }
        if (value instanceof Collection<?> collection) {
            List<String> lines = new ArrayList<>(collection.size());
            for (Object element : collection) {
                lines.add(scalar(element));
            }
            return block("size", lines, orderMatters);
        }
        if (value.getClass().isArray()) {
            int length = Array.getLength(value);
            List<String> lines = new ArrayList<>(length);
            for (int i = 0; i < length; i++) {
                lines.add(scalar(Array.get(value, i)));
            }
            return block("size", lines, orderMatters);
        }
        return scalar(value);
    }

    private static String block(String kind, List<String> lines, boolean orderMatters) {
        if (!orderMatters) {
            Collections.sort(lines);
        }
        StringBuilder out = new StringBuilder(kind).append(' ').append(lines.size());
        for (String line : lines) {
            out.append('\n').append(line);
        }
        return out.toString();
    }

    private static String scalar(Object value) {
        return String.valueOf(value).replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r");
    }
}
