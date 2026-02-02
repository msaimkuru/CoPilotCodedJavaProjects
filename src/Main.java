public class Main {
    private static final String[] METHOD_NAMES = {
            "Last value",
            "Mean",
            "Median",
            "Mode",
            "Linear regression",
            "Moving average",
            "Exponential smoothing",
            "Weighted average",
            "Quadratic fit",
            "Random baseline",
            "Last+diff",
            "Theil-Sen (robust linear)",
            "Holt's linear",
            "Cubic fit",
            "Savitzky-Golay (local quadratic)",
            "Trimmed mean",
            "Geometric mean",
            "Harmonic mean",
            "Forward differences",
            "Median of means"
    };

    public static void main(String[] args) {
        int[][] data = {
                {1, 2, 4, 8, 15},
                {2, 4, 8, 16, 31},
                {3, 6, 12, 24, 47},
                {4, 8, 16, 32, 63}
        };
        // example: clamp predictions to [1, 130]
        int[][] preds = RowPredictor.predictNextRows(data, 1, 130);
        System.out.println("Predictions (20 x M):");
        for (int i = 0; i < preds.length; i++) {
            String name = (i >= 0 && i < METHOD_NAMES.length) ? METHOD_NAMES[i] : "Unknown";
            System.out.print("Method " + i + " (" + name + "): ");
            for (int v : preds[i]) System.out.print(v + " ");
            System.out.println();
        }
    }
}