namespace SkippingContest;

public sealed partial class JointStrategy
{
    private const int BaseFeatures = 12;
    internal const int FeatureCount = 1 + BaseFeatures + BaseFeatures * (BaseFeatures + 1) / 2;
    internal static int Optional(int day, int score, ReadOnlySpan<double> p, ReadOnlySpan<double> det, double sum)
    {
        int mask = 0;
        for (int i = 0; i < 6; i++) if (Borderline(GetCost(day, score, p[i], sum - det[i]), p[i], day, score)) mask |= 1 << i;
        return mask;
    }


    internal static double ScenarioFeatures(Belief state, int day, int score, int fixedSkips, int optional, int asked,
        ReadOnlySpan<double> p, Span<double> features)
    {
        Span<double> q = stackalloc double[6], next = stackalloc double[6], denom = stackalloc double[6], noise = stackalloc double[6];
        Span<uint> masks = stackalloc uint[6];
        Span<double> baseF = stackalloc double[BaseFeatures];
        double random = Math.ScaleB(30.0, 1 - day), nDet = 0, selfZero = 0, entropy = 0, qSum = 0;
        uint predicted = Predictions[state.Previous];
        for (int i = 0; i < 6; i++)
        {
            int bit = 1 << i;
            bool conditioned = ((optional | fixedSkips) & bit) != 0;
            masks[i] = state.Masks[i];
            if (conditioned) masks[i] &= (asked & bit) != 0 ? predicted : ~predicted;
            noise[i] = conditioned ? random * .5 : random;
            denom[i] = noise[i] + Mass(masks[i]);
            q[i] = conditioned ? ((asked & bit) != 0 ? 1 : 0) : p[i];
            qSum += q[i]; nDet += 1 - noise[i] / denom[i];
            if ((masks[i] & (uint)bit) != 0) selfZero += 5 * (1 - q[i]) / denom[i];
            entropy += Math.Min(1, Count((int)masks[i]) / 6.0);
        }
        baseF[0] = nDet / 6; baseF[1] = qSum / 6; baseF[2] = selfZero / 3; baseF[3] = entropy / 6;
        baseF[4] = (day - 10) / 6.0; baseF[5] = Count(asked) / 3.0; baseF[6] = Count(optional) / 6.0;
        baseF[7] = (score + 1 + Count(fixedSkips) - day) / 24.0;
        for (int depth = 0; depth < 4; depth++)
        {
            double zeros = 0;
            for (int i = 0; i < 6; i++)
            {
                uint mask = masks[i]; double positives = .5 * noise[i];
                while (mask != 0)
                {
                    int h = System.Numerics.BitOperations.TrailingZeroCount(mask); mask &= mask - 1;
                    int row = Rows[h], a = System.Numerics.BitOperations.TrailingZeroCount((uint)row), b = System.Numerics.BitOperations.Log2((uint)row);
                    positives += (a == b ? q[a] : q[a] + q[b] - 2 * q[a] * q[b]) * (h < 6 ? 5 : 2);
                }
                next[i] = positives / denom[i];
                zeros += 1 - next[i] - .5 * noise[i] / denom[i];
            }
            baseF[8 + depth] = zeros / 6; next.CopyTo(q);
        }
        features[0] = 1; int index = 1;
        foreach (double v in baseF) features[index++] = v;
        for (int i = 0; i < BaseFeatures; i++) for (int j = 0; j <= i; j++) features[index++] = baseF[i] * baseF[j];
        return score + 101 - day + Count(fixedSkips) + (100 - day) * nDet * .5;
    }

    private static int ChooseJoint(Belief state, int day, int score, ReadOnlySpan<double> p, ReadOnlySpan<double> det,
        double total, int adaptive, int reference)
    {
        int optional = Optional(day, score, p, det, total);
        if (optional == 0) return reference;
        int fixedSkips = adaptive & ~optional;
        Span<double> survival = stackalloc double[64], reward = stackalloc double[64], features = stackalloc double[FeatureCount];
        for (int asked = optional; ; asked = (asked - 1) & optional)
        {
            double prob = 1;
            for (int i = 0; i < 6; i++) if ((optional & (1 << i)) != 0) prob *= (asked & (1 << i)) != 0 ? p[i] : 1 - p[i];
            double price = ScenarioFeatures(state, day, score, fixedSkips, optional, asked, p, features), a = 1;
            for (int i = 0; i < FeatureCount; i++) { price += 100 * RewardWeights[i] * features[i]; a += SurvivalWeights[i] * features[i]; }
            survival[asked] = prob * Math.Clamp(a, 0, 1); reward[asked] = prob * Math.Clamp(price, 0, 700);
            if (asked == 0) break;
        }
        int best = reference & optional; double bestValue = double.NegativeInfinity;
        for (int choice = optional; ; choice = (choice - 1) & optional)
        {
            double value = 0; int k = Count(choice);
            for (int asked = optional; ; asked = (asked - 1) & optional)
            {
                value += (asked & choice) == 0 ? k * survival[asked] : -reward[asked];
                if (asked == 0) break;
            }

            value -= .01 * Count(choice ^ (reference & optional));
            if (value > bestValue) { bestValue = value; best = choice; }
            if (choice == 0) break;
        }
        return fixedSkips | best;
    }
}
