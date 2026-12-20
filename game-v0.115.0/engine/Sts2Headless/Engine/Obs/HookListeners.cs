using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

public sealed partial class Observation
{
    // Reuse only complete lists, within this read-only choice enumeration.
    internal static ChoiceListenerScope ReuseChoiceListeners() =>
        new(RunnerOptimizations.ReuseChoices && MemoEnabled && _memo == null);

    internal readonly ref struct ChoiceListenerScope
    {
        private readonly bool _active;
        internal ChoiceListenerScope(bool active)
        {
            _active = active;
            if (active) MemoBegin();
        }

        public void Dispose()
        {
            if (_active) MemoEnd();
        }
    }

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
            __result = ViewInFrame(memo, (__instance, null), __result);
    }

    static void MemoRunListeners(RunState __instance, ICombatState? __0, ref IEnumerable<AbstractModel> __result)
    {
        if (Memo is { } memo)
            __result = ViewInFrame(memo, (__instance, __0), __result);
    }

    static IEnumerable<AbstractModel> ViewInFrame(EncodeMemo memo, (object, object?) key, IEnumerable<AbstractModel> source)
    {
        return RunnerOptimizations.Enabled && memo.HookListeners.TryGetValue(key, out var previous)
            ? new Reuse(memo, FrozenEpoch, previous, source)
            : ListenInFrame(memo, FrozenEpoch, key, source);
    }

    sealed class Reuse(EncodeMemo memo, int epoch, List<AbstractModel> previous, IEnumerable<AbstractModel> source)
        : IEnumerable<AbstractModel>
    {
        public IEnumerator<AbstractModel> GetEnumerator()
        {
            if (epoch == FrozenEpoch && ReferenceEquals(memo, Memo)) return previous.GetEnumerator();
            return source.GetEnumerator();
        }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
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

        var captured = new List<AbstractModel>(RunnerOptimizations.Enabled ? 64 : 0);
        foreach (var listener in source)
        {
            captured.Add(listener);
            yield return listener;
        }
        if (epoch == FrozenEpoch && ReferenceEquals(memo, Memo))
            memo.HookListeners.TryAdd(key, captured);
    }
}
