using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

public sealed partial class Observation
{
    internal static void InstallHookListenerMemo(Harmony harmony)
    {
        void Patch(Type owner, Type[] parameters, string wrapper)
        {
            var target = GameCompat.Method(owner, "IterateHookListeners", "观测期间复用钩子监听者", parameters);
            var postfix = GameCompat.Own(typeof(Observation), wrapper);
            postfix.priority = Priority.Last;
            if (target != null && Harmony.GetPatchInfo(target) is { } patches)
                postfix.after = patches.Postfixes.Select(p => p.owner).Where(id => id != harmony.Id).Distinct().ToArray();
            GameCompat.Patch(harmony, target, $"{owner.Name}.IterateHookListeners", postfix: postfix);
        }

        Patch(typeof(CombatState), Type.EmptyTypes, nameof(MemoCombatListeners));
        Patch(typeof(RunState), new[] { typeof(ICombatState) }, nameof(MemoRunListeners));
    }

    static void MemoCombatListeners(CombatState __instance, ref IEnumerable<AbstractModel> __result)
    {
        if (Memo is { } memo)
            __result = ListenInFrame(memo, FrozenEpoch, (__instance, null), __result);
    }

    static void MemoRunListeners(RunState __instance, ICombatState? __0, ref IEnumerable<AbstractModel> __result)
    {
        if (Memo is { } memo)
            __result = ListenInFrame(memo, FrozenEpoch, (__instance, __0), __result);
    }

    // Keep the native order, including listeners supplied by mods. Only a completed traversal
    // supplies a snapshot. A short-circuiting consumer can stop without touching later listeners.
    static IEnumerable<AbstractModel> ListenInFrame(EncodeMemo memo, int epoch, (object, object?) key,
        IEnumerable<AbstractModel> source)
    {
        if (epoch != FrozenEpoch || !ReferenceEquals(memo, Memo))
        {
            foreach (var listener in source) yield return listener;
            yield break;
        }
        if (memo.HookListeners.TryGetValue(key, out var previous))
        {
            foreach (var listener in previous) yield return listener;
            yield break;
        }

        var captured = new List<AbstractModel>();
        foreach (var listener in source)
        {
            captured.Add(listener);
            yield return listener;
        }
        if (epoch == FrozenEpoch && ReferenceEquals(memo, Memo))
            memo.HookListeners.TryAdd(key, captured);
    }
}
