using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using shadowversebydmod.Scripts.Beelzebub;

namespace Sts2Headless;

public sealed partial class Observation
{
    // The three counters are running totals of already resolved, public
    // actions. Use the native counters so a paused selection, replay or
    // cloned branch never has separate observation-side state.
    static class Casket40
    {
        const BindingFlags Access = BindingFlags.Instance | BindingFlags.NonPublic;

        internal static readonly PropertyInfo Watching =
            typeof(BeelzebubTributeCasket).GetProperty("Watching", Access)
                is { PropertyType: var p, GetMethod.IsStatic: false } prop && p == typeof(bool)
            ? prop : throw new MissingMemberException("TributeCasket.Watching");

        internal static readonly FieldInfo[] Counters =
            new[] { "_hits", "_energy", "_debuffs" }.Select(Counter).ToArray();

        static FieldInfo Counter(string name)
        {
            var f = typeof(BeelzebubTributeCasket).GetField(name, Access);
            if (f?.FieldType != typeof(int)) throw new MissingFieldException("TributeCasket." + name);
            return f;
        }
    }

    void SealProgress40(BeelzebubTributeCasket box, Zone zone)
    {
        if (!V30 || zone != Zone.Ally || box.Seals == 7 ||
            !CombatManager.Instance.IsInProgress || box.Owner?.PlayerCombatState == null ||
            GetP(Casket40.Watching, box) is not true) return;

        // The first two reset each player turn, the third each combat.
        // A lit seal stays represented in slots 10..12. Its old progress
        // is irrelevant and the mod may continue counting past its goal.
        ReadOnlySpan<int> targets = [8, 5, 6];
        _f[16] = 1;
        for (int i = 0; i < targets.Length; ++i)
        {
            if ((box.Seals & (1 << i)) != 0) continue;
            int n = (int)GetF(Casket40.Counters[i], box)!;
            if ((uint)n >= (uint)targets[i]) throw new InvalidDataException("Inconsistent unlit seal");
            _f[17 + i] = n / (float)targets[i];
        }
    }
}
