using System.Numerics;
using System.Runtime.CompilerServices;

namespace SkippingContest;

public sealed partial class JointStrategy : ISkipStrategy
{
    [InlineArray(6)]
    internal struct Masks { private uint first; }
    internal struct Belief
    {
        public Masks Masks;
        public int Previous;
        public static Belief Initial()
        {
            var value = new Belief();
            for (int i = 0; i < 6; i++) value.Masks[i] = (1u << 21) - 1;
            return value;
        }
        public void Observe(int outcome)
        {
            uint prediction = Predictions[Previous];
            for (int i = 0; i < 6; i++) Masks[i] &= (outcome & (1 << i)) != 0 ? prediction : ~prediction;
            Previous = outcome;
        }
    }

    private static readonly int[] Rows = Enumerable.Range(0, 6).Select(i => 1 << i)
        .Concat(from a in Enumerable.Range(0, 6) from b in Enumerable.Range(a + 1, 5 - a) select (1 << a) | (1 << b)).ToArray();
    private static readonly uint[] Predictions = Enumerable.Range(0, 64).Select(x =>
        Rows.Select((row, h) => ((BitOperations.PopCount((uint)(row & x)) & 1) != 0) ? 1u << h : 0u).Aggregate((a, b) => a | b)).ToArray();
    private static int Mass(uint mask) => 5 * BitOperations.PopCount(mask & 63) + 2 * BitOperations.PopCount(mask >> 6);
    internal static int Count(int x) => BitOperations.PopCount((uint)x);
    private Belief historyState;
    private int score;
    private int processed;
    public string Name => mode == "multi" ? "Independent skip decisions" : "Joint skip decision";
    private readonly string mode;
#if INDEPENDENT_DECISIONS
    public JointStrategy() : this("multi") { }
#else
    public JointStrategy() : this("joint") { }
#endif
    internal JointStrategy(string mode) { this.mode = mode; }
    public bool[] DecideDay(int day, IReadOnlyStudentHistory history)
    {
        if (day == 1 || processed >= day)
        {
            historyState = Belief.Initial();
            processed = 0;
            score = 0;
        }
        while (processed < day - 1)
        {
            processed++;
            score++;
            int outcome = 0;
            for (int i = 0; i < 6; i++)
            {
                if (!history.Attended(processed, (Subject)i)) score++;
                else if (history.WasAsked(processed, (Subject)i) == true) outcome |= 1 << i;
            }
            historyState.Observe(outcome);
        }
        Span<double> p = stackalloc double[6];
        Span<double> det = stackalloc double[6];
        var total = Predict(historyState, day, p, det);
        int mask = Baseline(day, score, p, det, total);
        if (day >= 6 && day <= 16)
        {
            Span<double> features = stackalloc double[21];
            int original = mask;
            double best = .015;
            int flip = 0;
            int flips = 0;
            for (int i = 0; i < 6; i++)
            {
                double cost = Cost(day, score, p[i], total - det[i]);
                if (!Borderline(cost, p[i], day, score)) continue;
                Features(historyState, day, score, i, p, det, total, cost, features);
                double gain = 1 - cost;
                for (int j = 0; j < features.Length; j++) gain += Weights[j] * features[j];
                double improvement = (mask & (1 << i)) != 0 ? -gain : gain;
                if (improvement > .015) flips |= 1 << i;
                if (improvement > best)
                {
                    best = improvement;
                    flip = 1 << i;
                }
            }
            mask = mode == "multi" ? original ^ flips : ChooseJoint(historyState, day, score, p, det, total, original, original ^ flip);
        }
        var result = new bool[6];
        for (int i = 0; i < 6; i++) result[i] = (mask & (1 << i)) == 0;
        return result;
    }
    internal static double Predict(Belief state, int day, Span<double> p, Span<double> det)
    {
        double random = Math.ScaleB(30.0, 1 - day);
        double sum = 0;
        for (int i = 0; i < 6; i++)
        {
            var mask = state.Masks[i];
            int m = Mass(mask);
            p[i] = (.5 * random + Mass(mask & Predictions[state.Previous])) / (m + random);
            det[i] = m / (m + random);
            sum += det[i];
        }
        return sum;
    }
    private static double Cost(int day, int score, double p, double otherDet) =>
        p * (score + 102 - day + (100 - day) * .5 * otherDet);
    internal static bool Borderline(double cost, double p, int day, int score) =>
        cost > .52 && cost < 1.38 && p < 1.0 / (score + 102 - day);
    internal static int Baseline(int day, int score, ReadOnlySpan<double> p, ReadOnlySpan<double> det, double sum)
    {
        int mask = 0;
        for (int i = 0; i < 6; i++)
            if (day >= 17 ? p[i] <= .001 : p[i] < 1.0 / (score + 102 - day) && Cost(day, score, p[i], sum - det[i]) < .85) mask |= 1 << i;
        return mask;
    }
    internal static double GetCost(int day, int score, double p, double otherDet) => Cost(day, score, p, otherDet);

    internal static void Features(Belief state, int day, int score, int subject, ReadOnlySpan<double> p,
        ReadOnlySpan<double> det, double sum, double cost, Span<double> f)
    {
        Span<double> q = stackalloc double[6];
        Span<double> next = stackalloc double[6];
        p.CopyTo(q);
        q[subject] = 1;
        double random = Math.ScaleB(30.0, 1 - day);
        double selfZero = 0;
        double dependence = 0;
        double ambiguity = 0;
        for (int i = 0; i < 6; i++)
        {
            if (i == subject) continue;
            uint mask = state.Masks[i];
            double z = random + Mass(mask);
            if ((mask & (1u << i)) != 0) selfZero += 5 * (1 - q[i]) / z;
            ambiguity += Math.Min(1, BitOperations.PopCount(mask) / 5.0);
            while (mask != 0)
            {
                int h = BitOperations.TrailingZeroCount(mask);
                mask &= mask - 1;
                if ((Rows[h] & (1 << subject)) != 0) dependence += (h < 6 ? 5 : 2) / z;
            }
        }
        double tomorrow = 0;
        double later = 0;
        for (int step = 0; step < 3; step++)
        {
            double expectedZeros = 0;
            for (int i = 0; i < 6; i++)
            {
                if (i == subject) { next[i] = .5; continue; }
                uint mask = state.Masks[i];
                double z = random + Mass(mask);
                double value = .5 * random / z;
                while (mask != 0)
                {
                    int h = BitOperations.TrailingZeroCount(mask);
                    mask &= mask - 1;
                    int row = Rows[h];
                    int a = BitOperations.TrailingZeroCount((uint)row);
                    int b = BitOperations.Log2((uint)row);
                    double question = a == b ? q[a] : q[a] + q[b] - 2 * q[a] * q[b];
                    value += question * (h < 6 ? 5 : 2) / z;
                }
                next[i] = value;
                expectedZeros += 1 - value - .5 * (1 - det[i]);
            }
            if (step == 0) tomorrow = expectedZeros;
            later = expectedZeros;
            next.CopyTo(q);
        }
        double other = sum - det[subject];
        double horizon = p[subject] * (100 - day);
        f[0] = 1;
        f[1] = cost;
        f[2] = horizon;
        f[3] = horizon * other;
        f[4] = horizon * tomorrow;
        f[5] = horizon * later;
        f[6] = horizon * selfZero;
        f[7] = horizon * dependence;
        f[8] = horizon * ambiguity;
        f[9] = state.Previous == 0 ? 1 : 0;
        f[10] = Count(state.Previous) / 6.0;
        f[11] = (day - 10) / 6.0;
        f[12] = (score - day + 1) / 24.0;
        f[13] = p[subject] * (score + 101 - day);
        f[14] = f[9] * horizon;
        f[15] = horizon * other * other / 5;
        f[16] = f[9] * f[6];
        f[17] = f[11] * cost;
        f[18] = horizon * later * later / 5;
        f[19] = f[10] * horizon;
        f[20] = f[7] * f[6];
    }
}
