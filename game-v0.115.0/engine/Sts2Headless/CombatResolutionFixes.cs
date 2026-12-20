using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

internal static class CombatResolutionFixes
{
    // Unkilling can trigger a separate, lethal attack inside AfterCurrentHpChanged.
    // Follow the particular awaited HP update, including continuations after a choice.
    private sealed class HpChange(Creature creature)
    {
        public Creature Target => creature;
        public bool DeathDelivered { get; private set; }
        public void Close() => DeathDelivered = false;
        public void OnDeath(Creature _) => DeathDelivered = true;
        public void OnHpChanged(int oldHp, int newHp)
        {
            if (oldHp == 0 && newHp > 0) DeathDelivered = false;
        }
    }

    private static readonly AsyncLocal<HpChange?> CurrentHpChange = new();

    internal static void Install(Harmony harmony)
    {
        var bomb = AccessTools.DeclaredMethod(typeof(TheBomb), "OnPlay");
        harmony.Patch(AccessTools.AsyncMoveNext(bomb),
            transpiler: new HarmonyMethod(typeof(CombatResolutionFixes), nameof(BombCalls)));

        // The adapter is present in the Forestcraft profile for v0.114.0.
        var helper = AccessTools.TypeByName("shadowversebydmod.Scripts.Utils.UnkillingHelper");
        if (helper == null) return;
        var reduce = AccessTools.DeclaredMethod(helper, "ReduceHealthWithoutKilling");
        harmony.Patch(AccessTools.AsyncMoveNext(reduce),
            transpiler: new HarmonyMethod(typeof(CombatResolutionFixes), nameof(UnkillingCalls)));
        var setHp = AccessTools.Method(typeof(CreatureCmd), nameof(CreatureCmd.SetCurrentHp));
        harmony.Patch(AccessTools.AsyncMoveNext(setHp),
            transpiler: new HarmonyMethod(typeof(CombatResolutionFixes), nameof(HpCalls)));
    }

    private static IEnumerable<CodeInstruction> BombCalls(IEnumerable<CodeInstruction> code) =>
        ReplaceCall(code, m => m.DeclaringType == typeof(TheBombPower) && m.Name == nameof(TheBombPower.SetDamage), nameof(SetAppliedBombDamage));

    private static IEnumerable<CodeInstruction> UnkillingCalls(IEnumerable<CodeInstruction> code) =>
        ReplaceCall(code, m => m.Name == nameof(CreatureCmd.SetCurrentHp) && (m.DeclaringType == typeof(CreatureCmd)
            || m.DeclaringType?.FullName == "shadowversebydmod.Scripts.Extensions.CreatureCmdCompat"), nameof(SetUnkillingHp));

    private static IEnumerable<CodeInstruction> HpCalls(IEnumerable<CodeInstruction> code)
    {
        var kill = AccessTools.Method(typeof(CreatureCmd), nameof(CreatureCmd.Kill), new[] { typeof(Creature), typeof(bool) });
        return ReplaceCall(code, m => m == kill, nameof(ResolveHpDeath));
    }

    private static IEnumerable<CodeInstruction> ReplaceCall(IEnumerable<CodeInstruction> code, Func<MethodInfo, bool> match, string replacement)
    {
        var instructions = code.ToList();
        var call = instructions.Single(i => (i.opcode == OpCodes.Call || i.opcode == OpCodes.Callvirt) && i.operand is MethodInfo m && match(m));
        call.opcode = OpCodes.Call;
        call.operand = AccessTools.DeclaredMethod(typeof(CombatResolutionFixes), replacement);
        return instructions;
    }

    // PowerCmd.Apply returns null once combat is ending. The original card sets
    // damage only on the new power, so there is no follow-up when none was applied.
    private static void SetAppliedBombDamage(TheBombPower? power, decimal damage) => power?.SetDamage(damage);

    private static async Task SetUnkillingHp(Creature target, decimal amount)
    {
        if (target.CurrentHp == amount)
        {
            await CreatureCmd.SetCurrentHp(target, amount);
            return;
        }
        var parent = CurrentHpChange.Value;
        var change = new HpChange(target);
        CurrentHpChange.Value = change;
        target.Died += change.OnDeath;
        target.CurrentHpChanged += change.OnHpChanged;
        try
        {
            await CreatureCmd.SetCurrentHp(target, amount);
        }
        finally
        {
            target.Died -= change.OnDeath;
            target.CurrentHpChanged -= change.OnHpChanged;
            // A task started by a hook can outlive this update with a captured context.
            change.Close();
            CurrentHpChange.Value = parent;
        }
    }

    private static Task ResolveHpDeath(Creature creature, bool force)
    {
        var change = CurrentHpChange.Value;
        if (!force && change is { DeathDelivered: true } && change.Target == creature)
            return Task.CompletedTask;
        return CreatureCmd.Kill(creature, force);
    }
}
