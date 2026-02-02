import java.util.*;

public class RowPredictor {
    // Returns 20 x M predictions for the next row given N x M integer data
    // Each predicted element is clamped to the closed range [minAllowed, maxAllowed].
    public static int[][] predictNextRows(int[][] data, int minAllowed, int maxAllowed) {
        if (data == null || data.length == 0) return new int[20][0];
        if (minAllowed > maxAllowed) { int t = minAllowed; minAllowed = maxAllowed; maxAllowed = t; }
        int N = data.length;
        int M = data[0].length;
        int[][] out = new int[20][M];

        for (int j = 0; j < M; j++) {
            int[] col = new int[N];
            for (int i = 0; i < N; i++) col[i] = data[i][j];

            out[0][j] = clamp(predictLast(col), minAllowed, maxAllowed);
            out[1][j] = clamp(predictMean(col), minAllowed, maxAllowed);
            out[2][j] = clamp(predictMedian(col), minAllowed, maxAllowed);
            out[3][j] = clamp(predictMode(col), minAllowed, maxAllowed);
            out[4][j] = clamp(predictLinear(col), minAllowed, maxAllowed);
            out[5][j] = clamp(predictMovingAverage(col, Math.min(3, N)), minAllowed, maxAllowed);
            out[6][j] = clamp(predictExpSmooth(col, 0.5), minAllowed, maxAllowed);
            out[7][j] = clamp(predictWeighted(col), minAllowed, maxAllowed);
            out[8][j] = clamp(predictQuadratic(col), minAllowed, maxAllowed);
            out[9][j] = clamp(predictRandomBaseline(col), minAllowed, maxAllowed);

            // New numerical-analysis-ish methods:
            out[10][j] = clamp(predictLastDiff(col), minAllowed, maxAllowed);              // last + diff
            out[11][j] = clamp(predictTheilSen(col), minAllowed, maxAllowed);             // robust slope
            out[12][j] = clamp(predictHoltLinear(col, 0.6, 0.3), minAllowed, maxAllowed); // Holt's linear
            out[13][j] = clamp(predictCubic(col), minAllowed, maxAllowed);                // cubic poly fit
            out[14][j] = clamp(predictSavitzkyGolay(col), minAllowed, maxAllowed);        // local quadratic fit
            out[15][j] = clamp(predictTrimmedMean(col), minAllowed, maxAllowed);          // trimmed mean
            out[16][j] = clamp(predictGeometricMean(col), minAllowed, maxAllowed);        // geometric mean
            out[17][j] = clamp(predictHarmonicMean(col), minAllowed, maxAllowed);         // harmonic mean
            out[18][j] = clamp(predictForwardDifferences(col), minAllowed, maxAllowed);   // finite-difference extrapolation
            out[19][j] = clamp(predictMedianOfMeans(col), minAllowed, maxAllowed);        // median of window means
        }
        return out;
    }

    private static int clamp(int v, int min, int max) {
        if (v < min) return min;
        if (v > max) return max;
        return v;
    }

    private static int predictLast(int[] a) {
        return a.length == 0 ? 0 : a[a.length - 1];
    }

    private static int predictMean(int[] a) {
        if (a.length == 0) return 0;
        double sum = 0; for (int v : a) sum += v;
        return (int) Math.round(sum / a.length);
    }

    private static int predictMedian(int[] a) {
        if (a.length == 0) return 0;
        int[] b = Arrays.copyOf(a, a.length);
        Arrays.sort(b);
        int n = b.length;
        if ((n & 1) == 1) return b[n / 2];
        return (b[n / 2 - 1] + b[n / 2]) / 2;
    }

    private static int predictMode(int[] a) {
        if (a.length == 0) return 0;
        Map<Integer, Integer> freq = new HashMap<>();
        for (int v : a) freq.put(v, freq.getOrDefault(v, 0) + 1);
        int mode = a[0], best = 0;
        for (Map.Entry<Integer, Integer> e : freq.entrySet()) {
            int val = e.getKey(), f = e.getValue();
            if (f > best || (f == best && val < mode)) { best = f; mode = val; }
        }
        return mode;
    }

    private static int predictLinear(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n == 1) return a[0];
        double sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
        for (int i = 0; i < n; i++) {
            sumX += i; sumY += a[i];
            sumXY += i * (double) a[i];
            sumXX += i * (double) i;
        }
        double denom = n * sumXX - sumX * sumX;
        double slope = denom == 0 ? 0 : (n * sumXY - sumX * sumY) / denom;
        double intercept = (sumY - slope * sumX) / n;
        double pred = slope * n + intercept;
        return (int) Math.round(pred);
    }

    private static int predictMovingAverage(int[] a, int k) {
        int n = a.length;
        if (n == 0) return 0;
        k = Math.max(1, Math.min(k, n));
        double sum = 0;
        for (int i = n - k; i < n; i++) sum += a[i];
        return (int) Math.round(sum / k);
    }

    private static int predictExpSmooth(int[] a, double alpha) {
        if (a.length == 0) return 0;
        double s = a[0];
        for (int i = 1; i < a.length; i++) s = alpha * a[i] + (1 - alpha) * s;
        return (int) Math.round(s);
    }

    private static int predictWeighted(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        double wsum = 0, sum = 0;
        for (int i = 0; i < n; i++) {
            double w = i + 1; // recent items heavier
            sum += a[i] * w;
            wsum += w;
        }
        return (int) Math.round(sum / wsum);
    }

    private static int predictQuadratic(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n < 3) return predictLinear(a); // fallback
        double S0 = n;
        double S1 = 0, S2 = 0, S3 = 0, S4 = 0;
        double Sy = 0, StY = 0, St2Y = 0;
        for (int i = 0; i < n; i++) {
            double t = i;
            double t2 = t * t;
            S1 += t; S2 += t2; S3 += t2 * t; S4 += t2 * t2;
            Sy += a[i]; StY += t * a[i]; St2Y += t2 * a[i];
        }
        double[][] mat = {
                {S4, S3, S2, St2Y},
                {S3, S2, S1, StY},
                {S2, S1, S0, Sy}
        };
        double[] sol = solveN(mat, 3);
        if (sol == null) return predictLinear(a);
        double A = sol[0], B = sol[1], C = sol[2];
        double pred = A * n * n + B * n + C;
        return (int) Math.round(pred);
    }

    private static int predictRandomBaseline(int[] a) {
        if (a.length == 0) return 0;
        double mean = predictMean(a);
        double std = 0;
        for (int v : a) std += (v - mean) * (v - mean);
        std = Math.sqrt(std / a.length);
        Random r = new Random(Arrays.hashCode(a)); // deterministic per column
        double noise = (r.nextDouble() * 2 - 1) * std;
        return (int) Math.round(mean + noise);
    }

    // ---------- New numerical methods ----------

    // 10: simple last + diff extrapolation
    private static int predictLastDiff(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n == 1) return a[0];
        int last = a[n - 1], prev = a[n - 2];
        return last + (last - prev);
    }

    // 11: Theil-Sen estimator (median of pairwise slopes)
    private static int predictTheilSen(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n == 1) return a[0];
        List<Double> slopes = new ArrayList<>();
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) slopes.add((a[j] - a[i]) / (double) (j - i));
        Collections.sort(slopes);
        double slope = slopes.get(slopes.size() / 2);
        // intercept as median of (y - slope*x)
        double[] intercepts = new double[n];
        for (int i = 0; i < n; i++) intercepts[i] = a[i] - slope * i;
        Arrays.sort(intercepts);
        double intercept = intercepts[n / 2];
        double pred = slope * n + intercept;
        return (int) Math.round(pred);
    }

    // 12: Holt's linear method (level + trend)
    private static int predictHoltLinear(int[] a, double alpha, double beta) {
        int n = a.length;
        if (n == 0) return 0;
        double level = a[0];
        double trend = n > 1 ? a[1] - a[0] : 0;
        for (int i = 1; i < n; i++) {
            double value = a[i];
            double newLevel = alpha * value + (1 - alpha) * (level + trend);
            double newTrend = beta * (newLevel - level) + (1 - beta) * trend;
            level = newLevel; trend = newTrend;
        }
        double pred = level + trend;
        return (int) Math.round(pred);
    }

    // 13: cubic polynomial fit (degree 3) using normal equations
    private static int predictCubic(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n < 4) return predictQuadratic(a);
        // build X^T X and X^T y for degree 3: columns [1, t, t^2, t^3]
        int deg = 3, m = deg + 1;
        double[][] XtX = new double[m][m];
        double[] Xty = new double[m];
        for (int i = 0; i < n; i++) {
            double t = i;
            double[] v = new double[m];
            v[0] = 1; for (int j = 1; j < m; j++) v[j] = v[j - 1] * t;
            for (int r = 0; r < m; r++) {
                for (int c = 0; c < m; c++) XtX[r][c] += v[r] * v[c];
                Xty[r] += v[r] * a[i];
            }
        }
        double[][] aug = new double[m][m + 1];
        for (int i = 0; i < m; i++) {
            System.arraycopy(XtX[i], 0, aug[i], 0, m);
            aug[i][m] = Xty[i];
        }
        double[] sol = solveN(aug, m);
        if (sol == null) return predictQuadratic(a);
        double pred = 0;
        for (int j = 0; j < m; j++) pred += sol[j] * Math.pow(n, j);
        return (int) Math.round(pred);
    }

    // 14: Savitzky-Golay like local quadratic fit on last window (size up to 5)
    private static int predictSavitzkyGolay(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        int w = Math.min(5, n);
        if (w < 3) return predictLinear(a);
        int start = n - w;
        // fit quadratic to points with t = 0..w-1
        double[][] XtX = new double[3][3];
        double[] Xty = new double[3];
        for (int i = 0; i < w; i++) {
            double t = i;
            double[] row = {1, t, t * t};
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) XtX[r][c] += row[r] * row[c];
                Xty[r] += row[r] * a[start + i];
            }
        }
        double[][] aug = {
                {XtX[0][0], XtX[0][1], XtX[0][2], Xty[0]},
                {XtX[1][0], XtX[1][1], XtX[1][2], Xty[1]},
                {XtX[2][0], XtX[2][1], XtX[2][2], Xty[2]}
        };
        double[] sol = solveN(aug, 3);
        if (sol == null) return predictLinear(a);
        double pred = sol[0] + sol[1] * w + sol[2] * w * w;
        return (int) Math.round(pred);
    }

    // 15: trimmed mean (remove 10% top/bottom)
    private static int predictTrimmedMean(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        int[] b = Arrays.copyOf(a, n);
        Arrays.sort(b);
        int cut = (int) Math.floor(n * 0.1);
        int start = cut, end = n - cut;
        if (start >= end) return predictMean(a);
        double sum = 0; for (int i = start; i < end; i++) sum += b[i];
        return (int) Math.round(sum / (end - start));
    }

    // 16: geometric mean (fallback to arithmetic if non-positive)
    private static int predictGeometricMean(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        double logSum = 0; int positive = 0;
        for (int v : a) if (v > 0) { logSum += Math.log(v); positive++; }
        if (positive == n && n > 0) {
            double gm = Math.exp(logSum / n);
            return (int) Math.round(gm);
        }
        return predictMean(a);
    }

    // 17: harmonic mean (only if all positive)
    private static int predictHarmonicMean(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        double sumRec = 0; for (int v : a) { if (v <= 0) return predictMean(a); sumRec += 1.0 / v; }
        return (int) Math.round(n / sumRec);
    }

    // 18: finite forward differences extrapolation using last up to 4 points
    private static int predictForwardDifferences(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        if (n == 1) return a[0];
        int k = Math.min(4, n);
        // take last k points, compute Newton forward based at last-k index
        double[] y = new double[k];
        for (int i = 0; i < k; i++) y[i] = a[n - k + i];
        // compute table of differences
        double[] dif = Arrays.copyOf(y, k);
        double next = dif[0];
        double factorial = 1;
        double h = 1.0;
        // Use backward differences to extrapolate one step beyond last
        // compute Newton series using last element as base
        // build difference table in place
        double[] lastRow = new double[k];
        for (int i = 0; i < k; i++) lastRow[i] = y[i];
        double[] firsts = new double[k];
        for (int order = 0; order < k; order++) {
            firsts[order] = lastRow[k - 1 - order]; // backward differences
            for (int i = 0; i < k - 1 - order; i++) {
                lastRow[i] = lastRow[i + 1] - lastRow[i];
            }
        }
        // Newton backward formula: f(n+1) = f_n + Δf_n + C(2,1)Δ^2 f_n + ...
        double pred = y[k - 1];
        double coeff = 1.0;
        for (int order = 1; order < k; order++) {
            coeff *= (order + 0.0) / (order); // maintain 1
            // combinatorial factor for step = 1: C(order, order) = 1 for backward? Use binomial coefficients
            double bin = 1;
            for (int t = 1; t <= order; t++) bin *= (1.0 + (t - 1)) / t; // effectively 1 but keep formula
            // simpler: use table of binomial coefficients for forward difference step=1 => sum of differences
            // We'll use finite difference contribution directly:
            pred += firsts[order];
        }
        return (int) Math.round(pred);
    }

    // 19: median of means of sliding windows of size 2..min(5,n)
    private static int predictMedianOfMeans(int[] a) {
        int n = a.length;
        if (n == 0) return 0;
        List<Double> means = new ArrayList<>();
        int maxW = Math.min(5, n);
        for (int w = 1; w <= maxW; w++) {
            double s = 0;
            for (int i = n - w; i < n; i++) s += a[i];
            means.add(s / w);
        }
        Collections.sort(means);
        double median = means.get(means.size() / 2);
        return (int) Math.round(median);
    }

    // Generic Gaussian elimination solver for n variables (augmented matrix of width n+1)
    // Returns null on failure (singular)
    private static double[] solveN(double[][] aug, int n) {
        double[][] a = new double[n][n + 1];
        for (int i = 0; i < n; i++) System.arraycopy(aug[i], 0, a[i], 0, n + 1);
        for (int i = 0; i < n; i++) {
            int pivot = i;
            for (int r = i + 1; r < n; r++) if (Math.abs(a[r][i]) > Math.abs(a[pivot][i])) pivot = r;
            if (Math.abs(a[pivot][i]) < 1e-12) return null;
            double[] tmp = a[i]; a[i] = a[pivot]; a[pivot] = tmp;
            double diag = a[i][i];
            for (int j = i; j < n + 1; j++) a[i][j] /= diag;
            for (int r = 0; r < n; r++) if (r != i) {
                double f = a[r][i];
                for (int c = i; c < n + 1; c++) a[r][c] -= f * a[i][c];
            }
        }
        double[] sol = new double[n];
        for (int i = 0; i < n; i++) sol[i] = a[i][n];
        return sol;
    }
}
