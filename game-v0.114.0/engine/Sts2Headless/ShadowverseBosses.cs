using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Acts;
using MegaCrit.Sts2.Core.Runs;
using shadowversebydmod.Scripts.CharBosses;
using shadowversebydmod.Scripts.Settings;
using STS2RitsuLib.RunData;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sts2Headless;

internal static class ShadowverseBosses
{
    static readonly Func<RunSavedData<ShadowverseBydRunConfig>> RunConfig =
        AccessTools.DeclaredMethod(typeof(ShadowverseBydRunSettings), "GetRunConfig")
            .CreateDelegate<Func<RunSavedData<ShadowverseBydRunConfig>>>();
    internal static void Enable(RunState state)
    {
        // Use the mod's registered run-config factory and preserve all other staged settings.
        RunConfig().Modify(state, config => config.ShadowverseBossesEnabled = true);
    }

    internal static void CheckRoute(RunState state)
    {
        // GenerateRooms has run its ordinary mod postfix, including the A10 second boss.
        if (!ShadowverseBydRunSettings.AreRunShadowverseBossesEnabled(state)
            || state.Acts.Where(a => a is Overgrowth or Underdocks or Hive or Glory)
                .Any(a => a.BossEncounter is not DownfallCharacterEncounter
                    || a.SecondBossEncounter != null && a.SecondBossEncounter is not DownfallCharacterEncounter))
            throw new InvalidOperationException("Shadowverse boss replacement did not apply to the generated run");
    }

    internal static string WithRoute(string? extra, RunState state)
    {
        var result = extra is null ? new JsonObject() : JsonNode.Parse(extra)!.AsObject();
        // Per-run evaluation evidence. The policy gets only the current act's public boss IDs in its header.
        result["shadowverse_boss_route"] = JsonSerializer.SerializeToNode(state.Acts.Select(a =>
            (a.SecondBossEncounter == null ? new[] { a.BossEncounter } : new[] { a.BossEncounter, a.SecondBossEncounter })
                .Select(e => e.Id.Entry).ToArray()).ToArray());
        return result.ToJsonString();
    }
}
