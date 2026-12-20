using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Cards;
using STS2RitsuLib.CardPiles;
namespace Sts2Headless;

// Replace array enumerator allocations only. No memo of container contents.
internal static class HeadlessPiles
{
    internal static void Install(Harmony h, Assembly runtime)
    {
        var host = runtime.GetType("STS2RitsuLib.CardPiles.Patches.ModCardPileAllPilesPatch");
        var method = host?.GetMethod("ContainsAllDefinitions", BindingFlags.NonPublic | BindingFlags.Static, null,
            new[] { typeof(IReadOnlyList<CardPile>), typeof(IReadOnlyList<ModCardPileDefinition>) }, null);
        if (method?.ReturnType != typeof(bool) || Harmony.GetPatchInfo(method) is { Owners.Count: > 0 }) return;
        h.Patch(method, prefix: new HarmonyMethod(typeof(HeadlessPiles), nameof(Contains)));
    }

    static bool Contains(IReadOnlyList<CardPile> __0, IReadOnlyList<ModCardPileDefinition> __1, ref bool __result)
    {
        if (__0 is not CardPile[] piles || __1 is not ModCardPileDefinition[] definitions) return true;
        foreach (var d in definitions)
        {
            bool found = false;
            foreach (var pile in piles)
                if (pile is ModCardPile p && ReferenceEquals(p.Definition, d)) { found = true; break; }
            if (!found) { __result = false; return false; }
        }
        __result = true;
        return false;
    }
}
