using System.Collections;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.Interfaces;
using shadowversebydmod.Scripts.Powers;
using shadowversebydmod.Scripts.Utils;
namespace Sts2Headless;

/// <summary>
/// The pinned SV module has one sealed power that can repeat a turn-end effect.
/// Prove a negative against the live power lists. Never cache the answer across
/// callbacks. Defer every positive or unrecognised case to the full mod query.
/// </summary>
internal static class VerifiedRepeat
{
    static IList? _subscribers;
    static int _expectedCount;
    static IEnumerator? _stamp;
    static volatile bool _foreign;
    static long _queries, _fast;
    static bool ExpectedSubscriptions(IList list)
    {
        var module = typeof(EndTurnRepeatHelper).Module;
        var ids = RunnerOptimizations.ExpectedHooks(module.ModuleVersionId);
        if (ids.IsEmpty || list.Count != ids.Length) return false;
        for (int i = 0; i < ids.Length; ++i)
        {
            if (list[i] is not object sub ||
                AccessTools.DeclaredField(sub.GetType(), "id")?.GetValue(sub) is not string id ||
                id != "shadowversebydmod." + ids[i] + "_hooks" ||
                AccessTools.DeclaredField(sub.GetType(), "del")?.GetValue(sub) is not Delegate callback ||
                callback.GetInvocationList().Length != 1 || callback.Method.Module != module) return false;
        }
        return true;
    }

    static bool OtherProviderPossible(Assembly asm)
    {
        if (asm == typeof(VerifiedRepeat).Assembly || asm == typeof(EndTurnRepeatHelper).Assembly)
            return false;
        try
        {
            return asm.GetReferencedAssemblies().Any(n => n.Name == "shadowversebydmod");
        }
        catch (NotSupportedException) { return true; }
    }

    internal static void Install(Harmony h, Assembly runtime)
    {
        if (Environment.GetEnvironmentVariable("STS2_NO_REPEAT_CHECK") != null) return;
        var provider = typeof(IEndTurnEffectRepeatProvider);
        var types = provider.Assembly.GetTypes().Where(t => !t.IsAbstract && provider.IsAssignableFrom(t)).ToArray();
        if (types.Length != 1 || types[0] != typeof(ErraldeSignetConvictPower) ||
            !types[0].IsSealed || !typeof(PowerModel).IsAssignableFrom(types[0])) return;
        var method = AccessTools.DeclaredMethod(typeof(EndTurnRepeatHelper), nameof(EndTurnRepeatHelper.GetExtraTriggerCount), [typeof(Player)]);
        var field = AccessTools.DeclaredField(typeof(ModHelper), "_combatHookSubscribers");
        if (method?.ReturnType != typeof(int) || Harmony.GetPatchInfo(method) is { Owners.Count: > 0 } ||
            field?.GetValue(null) is not IList list) return;
        if (RunnerOptimizations.Audit)
            Console.Error.WriteLine($"[runner-audit] readonly={field.IsInitOnly} subscribers={string.Join(",", list.Cast<object>().Select(s => AccessTools.DeclaredField(s.GetType(), "id")?.GetValue(s)))}");
        if (!field.IsInitOnly || !list.GetType().IsGenericType ||
            list.GetType().GetGenericTypeDefinition() != typeof(List<>) || !ExpectedSubscriptions(list)) return;
        AppDomain.CurrentDomain.AssemblyLoad += (_, e) => { if (OtherProviderPossible(e.LoadedAssembly)) _foreign = true; };
        if (AppDomain.CurrentDomain.GetAssemblies().Any(OtherProviderPossible)) return;
        _subscribers = list;
        _expectedCount = list.Count;
        _stamp = list.GetEnumerator();
        h.Patch(method, prefix: new HarmonyMethod(typeof(VerifiedRepeat), nameof(Before)));
        if (RunnerOptimizations.Audit)
            AppDomain.CurrentDomain.ProcessExit += (_, _) =>
                Console.Error.WriteLine($"[runner-audit] repeat={_fast}/{_queries} foreign={_foreign}");
        Console.Error.WriteLine("[runner] Live check for extra end-turn triggers enabled");
    }

    static bool HasPower(IReadOnlyList<Creature> side)
    {
        for (int i = 0; i < side.Count; i++)
        {
            var powers = side[i].Powers;
            for (int j = 0; j < powers.Count; j++)
                if (powers[j] is ErraldeSignetConvictPower) return true;
        }
        return false;
    }

    // A readonly List<T> field still allows replacement of an element or
    // removal followed by insertion. Reset verifies its original version
    // without enumerating callbacks or allocating on each query.
    static bool Unchanged()
    {
        if (_foreign || _stamp == null || _subscribers?.Count != _expectedCount) return false;
        try { _stamp.Reset(); return true; }
        catch (InvalidOperationException) { _foreign = true; return false; }
    }

    internal static bool Before(Player __0, ref int __result)
    {
        if (RunnerOptimizations.Audit) ++_queries;
        if (!Unchanged() || __0.Creature.CombatState is not CombatState cs ||
            HasPower(cs.Allies) || HasPower(cs.Enemies)) return true;
        if (RunnerOptimizations.Audit) ++_fast;
        __result = 0;
        return false;
    }
}
