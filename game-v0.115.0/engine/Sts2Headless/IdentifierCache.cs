using System.Reflection;
using HarmonyLib;

namespace Sts2Headless;

/// <summary>Small, thread-local caches for two pure, ordinal string transforms.
/// For Slugify the stock dictionary fills during mod registration. Keep it
/// intact and cache recent misses separately. No ModelId or game object is
/// retained. Index collisions only evict entries.</summary>
internal static class IdentifierCache
{
    const int Size = 1024;
    const int MaxLength = 128;
    [ThreadStatic] static (string Key, string Value)[]? _stems;
    [ThreadStatic] static (string Key, string Value)[]? _overflow;
    internal static bool Active { get; private set; }

    internal static void Install(Harmony h, Assembly runtime)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_IDENTIFIER_CACHE") != null) return;
        var registry = runtime.GetType("STS2RitsuLib.Content.ModContentRegistry");
        if (registry == null) return;
        var normalize = AccessTools.DeclaredMethod(registry, "NormalizePublicStem", [typeof(string)]);
        if (normalize is not { IsStatic: true } || normalize.ReturnType != typeof(string) ||
            Harmony.GetPatchInfo(normalize) is { Owners.Count: > 0 }) return;
        h.Patch(normalize, prefix: new HarmonyMethod(typeof(IdentifierCache), nameof(Lookup)),
            postfix: new HarmonyMethod(typeof(IdentifierCache), nameof(Remember)));
        Active = true;
        Console.Error.WriteLine("[runner] Bounded public identifier cache enabled");
    }

    static bool Lookup(string __0, ref string __result, out int __state)
    {
        __state = -1;
        if (__0 is not { Length: > 0 and <= MaxLength }) return true;
        int index = __0.GetHashCode() & (Size - 1);
        ref var slot = ref (_stems ??= new (string, string)[Size])[index];
        if (slot.Key == __0)
        {
            __result = slot.Value;
            return false;
        }
        __state = index;
        return true;
    }

    static void Remember(string __0, string __result, int __state)
    {
        if (__state >= 0 && __result != null) _stems![__state] = (__0, __result);
    }

    internal static bool TryRead(string text, ref string result)
    {
        if (!Active || text.Length > MaxLength || _overflow == null) return false;
        ref var slot = ref _overflow[text.GetHashCode() & (Size - 1)];
        if (slot.Key != text) return false;
        result = slot.Value;
        return true;
    }

    internal static void Save(string text, string result)
    {
        if (!Active || text.Length > MaxLength) return;
        (_overflow ??= new (string, string)[Size])[text.GetHashCode() & (Size - 1)] = (text, result);
    }
}
