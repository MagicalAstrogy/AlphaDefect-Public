using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
namespace Sts2Headless;

// In RitsuLib 0.6.18, mod-supplied default capabilities always disable selective filtering.
internal static class FullListeners
{
    internal static void Install(Harmony h, Assembly runtime)
    {
        var type = runtime.GetType("STS2RitsuLib.Performance.ModelHookIndex");
        if (type == null) return;
        var scope = AccessTools.DeclaredMethod(type, "ScopeByQueryId", new[] { typeof(IEnumerable<AbstractModel>), typeof(int) });
        var query = AccessTools.DeclaredMethod(type, "CanFilterQuery");
        if (scope?.ReturnType != typeof(IEnumerable<AbstractModel>) || query?.ReturnType != typeof(bool)) return;
        h.Patch(scope, prefix: new HarmonyMethod(typeof(FullListeners), nameof(UseFullList)));
        h.Patch(query, prefix: new HarmonyMethod(typeof(FullListeners), nameof(Filter)));
    }
    static bool UseFullList(IEnumerable<AbstractModel> __0, ref IEnumerable<AbstractModel> __result)
    {
        if (!RunnerOptimizations.FullList()) return true;
        __result = __0;
        return false;
    }
    static bool Filter(ref bool __result)
    {
        if (!RunnerOptimizations.FullList()) return true;
        __result = false;
        return false;
    }
}
