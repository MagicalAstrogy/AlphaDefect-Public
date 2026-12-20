using System.Collections.Concurrent;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// The pinned library already looks up deterministic ModelId category names.
// Its postfix counts all entries under every lock even if the entry exists.
// On hits leave that cache alone; on misses run the original bounded insert.
internal static class SlugCache
{
    static Func<string, bool> _present = null!;
    static Action<string, string> _insert = null!;
    internal static void Install(Harmony h, Assembly runtime)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_SLUG_FAST") != null) return;
        const string ns = "STS2RitsuLib.Performance.Patches.CardCloneAndSerializationPatches";
        var type = runtime.GetType(ns);
        var patch = runtime.GetType(ns + "+ModelIdSlugifyCategoryCachePatch");
        if (type == null || patch == null) return;
        var target = AccessTools.DeclaredMethod(typeof(ModelId), "SlugifyCategory", [typeof(string)]);
        var postfix = AccessTools.DeclaredMethod(patch, "Postfix", [typeof(string), typeof(string)]);
        var field = AccessTools.DeclaredField(type, "CategorySlugCache");
        if (target?.ReturnType != typeof(string) || postfix?.ReturnType != typeof(void) ||
            field?.GetValue(null) is not ConcurrentDictionary<string, string> cache ||
            Harmony.GetPatchInfo(target)?.Postfixes.Count(p => p.PatchMethod == postfix) != 1) return;
        _present = cache.ContainsKey;
        _insert = postfix.CreateDelegate<Action<string, string>>();
        h.Patch(target, postfix: new HarmonyMethod(typeof(SlugCache), nameof(OnRead)));
        h.Unpatch(target, postfix);
        Console.Error.WriteLine("[runner] Bounded category cache hits enabled");
    }

    static void OnRead(string __0, string __result)
    {
        if (__0 != null && !_present(__0)) _insert(__0, __result);
    }
}
