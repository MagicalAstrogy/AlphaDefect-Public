using HarmonyLib;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using shadowversebydmod.Scripts.Beelzebub;
using shadowversebydmod.Scripts.KaiserServants;
using shadowversebydmod.Scripts.Settings;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sts2Headless;

// One native A10 run per process at a time. No writes to the user's profile.
// A fresh pre-victory profile in every episode also keeps the set of pacts
// independent of that worker's previous wins and of the number of workers.
internal static class KingRoute
{
    internal static bool Active => RunSession.RequireDownfallRoute;
    private static RunState? current;
    private static Milestones sent;
    private static bool killed;
    private static bool met;
    private static int seals, tributes;
    private static bool board, proof;
    private static readonly Func<IRunState,MapPoint,bool> Marked =
        AccessTools.DeclaredMethod(typeof(BeelzebubHl).Assembly.GetType(
            "shadowversebydmod.Scripts.Beelzebub.BeelzebubBranch", true)!, "Marked")
            .CreateDelegate<Func<IRunState,MapPoint,bool>>();
    internal static bool ChestOffer => Active && current?.CurrentRoom is TreasureRoom
        && current.Players[0].GetRelic<BeelzebubTributeCasket>() is { } box
        && (box.Tributes & 4) == 0;

    // The same predicate that paints the feather orbit above the elite.
    internal static bool Feather(RunState s, MapPoint p) =>
        Active && p.PointType == MapPointType.Elite && Marked(s, p);

    internal static MapPoint? MarkedElite(RunState state)
    {
        if (!Active || !ShadowverseBydRunSettings.TryGetRunConfig(state, out var c)
            || c.BeelzebubMarkedAct != state.CurrentActIndex) return null;
        return state.Map.GetAllMapPoints().FirstOrDefault(p => p.coord.col == c.BeelzebubMarkedCol
            && p.coord.row == c.BeelzebubMarkedRow && Feather(state,p));
    }
    private readonly record struct Milestones(int Seals, int Tributes, bool Board, bool Broken,
        bool Demand, bool Forged, bool Proof, int Pact, bool Entered, bool Met, bool Killed);

    internal static void Configure(RunState state, ShadowverseBydRunConfig config)
    {
        config.ShadowverseBossesEnabled = true;
        current = null;
        if (!Active) return;
        if (state.AscensionLevel != 10 || state.Players.Count != 1 || state.Acts.Count != 3
            || config.LegacyCampaignEnabled || config.TheWorldSandboxActive)
            throw new InvalidOperationException("Incompatible Beelzebub campaign");
        // Equal to the mod's seven-feather unlocked profile and only its
        // Beelzebub switch enabled. Keep v1's actual quest, not legacy entry.
        config.HiddenBoss = HiddenRoute.Beelzebub;
        config.BeelzebubUnlocked = true;
        config.BeelzebubFeathers = 7;
        config.BeelzebubRouteVersion = 1;
        config.BeelzebubFirstVictory = false;
        sent = default;
        killed = met = board = proof = false;
        seals = tributes = 0;
        current = state;
    }

    internal static void Install(Harmony h)
    {
        // In 1.7.0 the mod calls Win only after an unprevented final death
        // in tower form while a player survives. Never infer it from room name,
        // the persistent profile value, or the first health bar reaching zero.
        var target = AccessTools.DeclaredMethod(typeof(BeelzebubProfile), "Win", Type.EmptyTypes)
            ?? throw new MissingMethodException("BeelzebubProfile.Win");
        h.Patch(target, prefix: new HarmonyMethod(typeof(KingRoute), nameof(ObserveDeath)));
    }

    private static void ObserveDeath()
    {
        if (Active && current != null && ReferenceEquals(RunSession.State, current)
            && current.CurrentRoom is CombatRoom { Encounter: BeelzebubEncounter })
            killed = true;
    }

    // Keep Report's last-room detection even when auto_single crossed the entrance.
    internal static bool MissingFinalDeath(RunState state) =>
        Active && ReferenceEquals(current, state) && !killed
        && (met || state.CurrentRoom is CombatRoom { Encounter: BeelzebubEncounter });

    internal static void CheckOpening(RunState state)
    {
        if (!Active) return;
        var me = state.Players.Single();
        if (!ReferenceEquals(current, state)
            || !ShadowverseBydRunSettings.TryGetRunConfig(state, out var c)
            || c.HiddenBoss != HiddenRoute.Beelzebub || !c.BeelzebubUnlocked
            || c.BeelzebubFeathers != 7 || c.BeelzebubRouteVersion != 1 || c.BeelzebubFirstVictory
            || c.BeelzebubBroken || c.BeelzebubForged || c.BeelzebubDemandResolved
            || c.EnteredBeelzebubFight || c.BeelzebubPact != 0
            || me.GetRelic<BeelzebubTributeCasket>() is not { Seals: 0, Tributes: 0 }
            || me.GetRelic<BeelzebubBoardPiece>() != null || me.GetRelic<BeelzebubTowerProof>() != null)
            throw new InvalidOperationException("Native Beelzebub starting state missing or contaminated");
    }

    internal static string? Report(string? extra, RunState state, bool required)
    {
        if (!Active) return extra;
        if (!ReferenceEquals(current, state) || !ShadowverseBydRunSettings.TryGetRunConfig(state, out var c)
            || c.HiddenBoss != HiddenRoute.Beelzebub || c.BeelzebubRouteVersion != 1
            || c.TheWorldSandboxActive || c.LegacyCampaignEnabled || c.BeelzebubFirstVictory)
            throw new InvalidOperationException("Lost native Beelzebub route");
        var me = state.Players[0];
        if (me.GetRelic<BeelzebubTributeCasket>() is { } box)
        {
            seals |= box.Seals;
            tributes |= box.Tributes;
        }
        board |= me.GetRelic<BeelzebubBoardPiece>() != null;
        proof |= me.GetRelic<BeelzebubTowerProof>() != null;
        met |= state.CurrentRoom is CombatRoom { Encounter: BeelzebubEncounter };
        var row = new Milestones(seals, tributes, board, c.BeelzebubBroken, c.BeelzebubDemandResolved,
            c.BeelzebubForged, proof, c.BeelzebubPact, c.EnteredBeelzebubFight, met, killed);
        if (!required && row == sent) return extra;
        sent = row;
        var result = extra is null ? new JsonObject() : JsonNode.Parse(extra)!.AsObject();
        result.Add("beelzebub", JsonSerializer.SerializeToNode(row));
        return result.ToJsonString();
    }
}
