using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Cards;
using MinionLib.Component;
using MinionLib.Component.Interfaces;
using MinionLib.Targeting;
using MinionLib.Targeting.Utilities;

namespace Sts2Headless;

/// <summary>Fast path for MinionLib cards with one built-in target category.
/// Composite and custom categories still use the native resolver.</summary>
internal static class FastTargets
{
    static Func<ComponentsCardModel, TargetType> _read = null!;
    static AccessTools.FieldRef<ComponentsCardModel, List<ICardComponent>?> _list = null!;

    internal static void Install(Harmony h, Assembly runtime)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_TARGET_FAST") != null) return;
        var model = typeof(ComponentsCardModel);
        var targets = AccessTools.DeclaredPropertyGetter(model, "TargetType");
        var targetC = AccessTools.DeclaredPropertyGetter(model, "TargetTypeC");
        var field = AccessTools.DeclaredField(model, "_components");
        if (targets == null || targetC?.ReturnType != typeof(TargetType) ||
            field?.FieldType != typeof(List<ICardComponent>) ||
            Harmony.GetPatchInfo(targets) is { Owners.Count: > 0 }) return;
        _list = AccessTools.FieldRefAccess<ComponentsCardModel, List<ICardComponent>?>(field);
        _read = targetC.CreateDelegate<Func<ComponentsCardModel, TargetType>>();
        h.Patch(targets, prefix: new HarmonyMethod(typeof(FastTargets), nameof(Read)));
        Console.Error.WriteLine("[runner] Single target category shortcut enabled");
    }

    static bool Read(ComponentsCardModel __instance, ref TargetType __result)
    {
        if (_list(__instance) is not { } list) return true;
        // Keep the two virtual reads and deferred component order. The card
        // may have changed state even within the previous play.
        var appended = _read(__instance);
        var fallback = _read(__instance);
        List<TargetType>? extra = null;
        foreach (var component in list)
            if (component.ExtraTargetType is { } t) (extra ??= new()).Add(t);

        // The single-target union is either the only category, or empty
        // in which case GetWithBase returns the same category as fallback.
        if (extra == null && appended == fallback && !CustomTargetTypeManager.IsCustomTargetType(appended) &&
            CustomTargetTypeManager.TryGetCustomTargetType(appended, out _))
            __result = fallback;
        else
        {
            extra ??= new();
            extra.Add(appended);
            __result = SingleTargetTypesUnionManager.GetWithBase(extra, fallback);
        }
        return false;
    }
}
