using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

internal static class AlbertaCalamityAction
{
    const string DuplicateCard = "An item with the same key has already been added. Key: CARD.SHADOWVERSEBYDMOD_CARD_ALBERTA_THE_AUTUMNBLADE (";
    static readonly string[] BeforeCardHooks =
    {
        "MegaCrit.Sts2.Core.Models.Powers.CalamityPower.BeforeCardPlayed(",
        "MegaCrit.Sts2.Core.Models.Powers.StranglePower.BeforeCardPlayed(",
        "MegaCrit.Sts2.Core.Models.Powers.RupturePower.BeforeCardPlayed("
    };
    const string AlbertaHook = "shadowversebydmod.Scripts.Powers.AlbertaTheAutumnbladePower.AfterPowerAmountChanged(";
    static int handledBefore = -1;
    static int handledAfter = -1;

    internal static void Install()
    {
        GodotShim.H.Patch(AccessTools.Method(typeof(GameAction), nameof(GameAction.Execute)),
            prefix: new HarmonyMethod(typeof(AlbertaCalamityAction), nameof(Before)),
            postfix: new HarmonyMethod(typeof(AlbertaCalamityAction), nameof(After)));
    }

    static void Before(out int __state) => __state = GodotShim.ErrorTotal;

    static void After(GameAction __instance, ref Task __result, int __state)
    {
        if (__result.IsCompletedSuccessfully || __instance is not PlayCardAction ||
            !NonInteractiveMode.IsActive || !CombatManager.Instance.IsInProgress ||
            RunManager.Instance.DebugOnlyGetState()?.Players.FirstOrDefault()?.Creature.CombatState is not { } combat ||
            !combat.Creatures.Any(c => c.Powers.Any(p => p is CalamityPower or StranglePower or RupturePower)))
            return;
        __result = FinishPlay(__result, __instance, __state);
    }

    static async Task FinishPlay(Task play, GameAction action, int before)
    {
        try { await play; }
        catch (ArgumentException ex) when (
            action.State == GameActionState.Finished &&
            ReferenceEquals(RunManager.Instance.ActionExecutor.CurrentlyRunningAction, action) &&
            ex.Message.StartsWith(DuplicateCard, StringComparison.Ordinal) &&
            ex.StackTrace is { } stack && stack.Contains(AlbertaHook) &&
            GodotShim.ErrorTotal == before + 1 && GodotShim.LastErrorFull.Contains(ex.Message) &&
            GodotShim.LastErrorFull.Contains(AlbertaHook) &&
            BeforeCardHooks.Any(hook => stack.Contains(hook, StringComparison.Ordinal)
                && GodotShim.LastErrorFull.Contains(hook, StringComparison.Ordinal)))
        {
            // The interactive ActionExecutor logs this fault, finishes the native action and checks victory.
            // Its test-mode branch awaits the same fault and exits before those callbacks. Let that branch finish.
            handledBefore = before;
            handledAfter = GodotShim.ErrorTotal;
        }
    }

    internal static bool ConsumeFinishedPlay(int before)
    {
        var executor = RunManager.Instance.ActionExecutor;
        if (before != handledBefore || GodotShim.ErrorTotal != handledAfter ||
            executor.CurrentlyRunningAction != null || !executor.FinishedExecutingActions().IsCompletedSuccessfully)
            return false;
        handledBefore = handledAfter = -1;
        Console.Error.WriteLine("[finished-card-error] " + GodotShim.LastError);
        return true;
    }
}
