using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using shadowversebydmod.Scripts.CharBosses;

namespace Sts2Headless;

// A headless training scenario. The reference boss advances its own card engine;
// player damage, summons, debuffs and targeting only affect the live combat.
internal static class FixedBossHands
{
    static readonly Dictionary<DownfallCharacterBoss, Deal> Deals = new(ReferenceEqualityComparer.Instance);
    static readonly Func<BossCardInstance, BossCardInstance> CopyCard = AccessTools.DeclaredMethod(
        typeof(BossCardInstance), "Clone").CreateDelegate<Func<BossCardInstance, BossCardInstance>>();
    static readonly Action<DownfallBossCapability, Action<BossBattleState>> Change = AccessTools.DeclaredMethod(
        typeof(DownfallBossCapability), "Change").CreateDelegate<Action<DownfallBossCapability, Action<BossBattleState>>>();
    static readonly Action<BossCardEngine, BossBattleState, List<BossAction>, int> BeginAmulets = AmuletHook("BeginAmuletTurn");
    static readonly Action<BossCardEngine, BossBattleState, List<BossAction>, int> EndAmulets = AmuletHook("EndAmuletTurn");
    static readonly Dictionary<Type, Type> SideStartOwners = new();
    static readonly Func<BossCardEngine, BossBattleState, BossBattleState> Fuse = AccessTools.DeclaredMethod(
        typeof(DownfallCharacterBoss).Assembly.GetType("shadowversebydmod.Scripts.CharBosses.MysterianBossRules", true)!,
        "CreateFusionState").CreateDelegate<Func<BossCardEngine, BossBattleState, BossBattleState>>();
    static bool enabled;

    static Action<BossCardEngine, BossBattleState, List<BossAction>, int> AmuletHook(string name) =>
        AccessTools.DeclaredMethod(typeof(BossCardEngine), name).CreateDelegate<Action<BossCardEngine, BossBattleState, List<BossAction>, int>>();

    internal static void Reset(bool fixedHands)
    {
        enabled = fixedHands;
        Deals.Clear();
    }

    internal static void Install(Harmony harmony)
    {
        var type = typeof(DownfallCharacterBoss);
        harmony.Patch(AccessTools.DeclaredMethod(type, nameof(DownfallCharacterBoss.BeforeCombatStart)),
            prefix: new HarmonyMethod(typeof(FixedBossHands), nameof(Register)));
        harmony.Patch(AccessTools.DeclaredMethod(type, nameof(DownfallCharacterBoss.AfterAddedToRoom)),
            postfix: new HarmonyMethod(typeof(FixedBossHands), nameof(AfterAdded)));
        // Overrides can perform a phase change without calling the base hook. Apply the
        // deal after the outermost override, once all native preparation and evolution has finished.
        const string method = nameof(DownfallCharacterBoss.BeforeSideTurnStart);
        foreach (var concrete in type.Assembly.GetTypes().Where(t => !t.IsAbstract && type.IsAssignableFrom(t)))
            SideStartOwners[concrete] = AccessTools.Method(concrete, method).DeclaringType!;
        foreach (var owner in SideStartOwners.Values.Distinct())
            harmony.Patch(AccessTools.DeclaredMethod(owner, method), postfix: new HarmonyMethod(typeof(FixedBossHands), nameof(AfterSideStart)));
    }

    static void Register(DownfallCharacterBoss __instance)
    {
        if (!enabled || Deals.ContainsKey(__instance)) return;
        var state = __instance.State.Clone();
        var stats = BossSpec.Current.Archetype(state.Archetype);
        state.CurrentHp = state.InitialMaxHp = state.Ascension >= 8 ? stats.HpA8 : stats.Hp;
        Deals[__instance] = new Deal(state);
    }

    // The fused Mysterians enter mid-fight with Satan already prepared. Their deck
    // follows its own phase from that first hand, regardless of when the player triggered fusion.
    static void AfterAdded(DownfallCharacterBoss __instance, ref Task __result)
    {
        if (enabled && __instance is DownfallRuneMysterianFusion fused)
            __result = RegisterFusion(__result, fused);
    }

    static async Task RegisterFusion(Task added, DownfallRuneMysterianFusion boss)
    {
        await added;
        var combat = boss.CombatState;
        var parent = combat.Enemies.Select(c => c.Monster).OfType<DownfallRuneMysterian>()
            .First(m => m != boss && Deals.ContainsKey(m));
        int start = Math.Max(1, combat.RoundNumber);
        var phase = new Deal(Fuse(new BossCardEngine(BossSpec.Current), Deals[parent].FusionOrigin!), start);
        Deals[boss] = phase;
        Change(boss.Battle, state => MatchHand(state, phase.HandFor(start)));
    }

    static void AfterSideStart(DownfallCharacterBoss __instance, CombatSide side,
        System.Reflection.MethodBase __originalMethod, ref Task __result)
    {
        if (!enabled || side != CombatSide.Player || !Deals.TryGetValue(__instance, out var deal)) return;
        if (__originalMethod.DeclaringType != SideStartOwners[__instance.GetType()]) return;
        __result = ApplyAfterPreparation(__result, __instance, deal);
    }

    static async Task ApplyAfterPreparation(Task preparation, DownfallCharacterBoss boss, Deal deal)
    {
        await preparation;
        if (boss.CombatState is not { } combat || boss.State.Rune.Mysterian.Retired) return;
        var hand = deal.HandFor(Math.Max(1, combat.RoundNumber));
        Change(boss.Battle, state => MatchHand(state, hand));
    }

    sealed class Deal(BossBattleState initial, int firstRound = 1)
    {
        internal BossBattleState? FusionOrigin { get; } = initial.Archetype == "RU_A3_MYSTERIAN" && !initial.Rune.Mysterian.Fused ? initial.Clone() : null;
        readonly BossCardEngine engine = new(BossSpec.Current);
        readonly BossBattleState reference = initial;
        readonly List<BossCardInstance[]> rounds = [];

        public BossCardInstance[] HandFor(int round)
        {
            int phaseRound = round - firstRound + 1;
            while (rounds.Count < phaseRound)
            {
                if (rounds.Count > 0)
                {
                    List<BossAction> actions = [];
                    BeginAmulets(engine, reference, actions, rounds.Count);
                    engine.BeginExecution(reference, actions);
                    while (engine.TryPlayNext(reference, actions)) { }
                    engine.Finish(reference, actions);
                    EndAmulets(engine, reference, actions, rounds.Count);
                }
                engine.Prepare(reference);
                engine.EvolveHandForPlayerTurn(reference);
                rounds.Add(reference.Hand.Select(CopyCard).ToArray());
            }
            return rounds[phaseRound - 1];
        }
    }

    static void MatchHand(BossBattleState live, BossCardInstance[] expected)
    {
        // Preserve instance IDs used by live crests, summons and pending actions. A
        // resident amulet or active power must never be removed to fill a hand slot.
        var available = live.Hand.Concat(live.Draw).Concat(live.Discard).ToList();
        var next = new List<BossCardInstance>(expected.Length);
        foreach (var source in expected)
        {
            var card = available.Find(c => c.Serial == source.Serial && c.Model == source.Model)
                ?? available.Find(c => c.Model == source.Model && c.RowId == source.RowId && c.CopyIndex == source.CopyIndex)
                ?? available.Find(c => c.Model == source.Model);
            if (card != null)
            {
                available.Remove(card);
                live.Draw.Remove(card);
                live.Discard.Remove(card);
            }
            // Use the reference copy's card-local state as well (cost modifiers, fusion,
            // spellboost, enchantments and per-card RNG). Keep a physical copy's live ID.
            var dealt = CopyCard(source);
            dealt.Serial = card?.Serial ?? live.NextSerial++;
            next.Add(dealt);
        }
        // Surplus native draws (e.g. Centennial Puzzle) return to the top in their
        // original order. Moving a card here is not a discard/play/exhaust trigger.
        live.Draw.InsertRange(0, live.Hand.Where(available.Contains));
        live.Hand.Clear();
        live.Hand.AddRange(next);
    }
}
