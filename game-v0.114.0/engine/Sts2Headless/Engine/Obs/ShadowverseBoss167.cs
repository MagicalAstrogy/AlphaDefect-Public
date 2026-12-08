using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.CharBosses;


namespace Sts2Headless;

internal static partial class BossPanelReads
{
    internal static readonly Type DuoHandIntent = ModType("DownfallHandIntent");
    internal static readonly Func<List<BossAction>, List<BossAction>> AmuletOwners =
        AccessTools.DeclaredMethod(ModType("BossHandIntentGroups"), "WithAmuletOwners").CreateDelegate<Func<List<BossAction>, List<BossAction>>>();
    internal static readonly Func<DownfallHavenBoss, DownfallHavenBoss?> Rival =
        AccessTools.PropertyGetter(typeof(DownfallHavenBoss), "Rival").CreateDelegate<Func<DownfallHavenBoss, DownfallHavenBoss?>>();
    internal static readonly Func<DownfallHavenBoss, Player, HavenHatredProgress> Hatred =
        AccessTools.DeclaredMethod(typeof(DownfallHavenBoss), "HatredFor").CreateDelegate<Func<DownfallHavenBoss, Player, HavenHatredProgress>>();
    internal static readonly Func<DownfallHavenBookBoss, bool> RodeoFirst =
        AccessTools.DeclaredMethod(ModType("HavenDuoTurnOrder"), "RodeoActsFirst").CreateDelegate<Func<DownfallHavenBookBoss, bool>>();
    internal static readonly Func<BossBattleState, bool> BurstAllowed =
        AccessTools.DeclaredMethod(ModType("HavenDuoRules"), "BurstAllowed").CreateDelegate<Func<BossBattleState, bool>>();
    internal static readonly Func<DownfallCharacterBoss, BossAction, Creature[], Creature[]> Targets =
        AccessTools.Method(typeof(DownfallCharacterBoss), "ActionTargets").CreateDelegate<Func<DownfallCharacterBoss, BossAction, Creature[], Creature[]>>();
    internal static readonly Func<BossAction, BossCardInstance[]?> FusionMaterials =
        AccessTools.PropertyGetter(typeof(BossAction), "RemovedFusionMaterials").CreateDelegate<Func<BossAction, BossCardInstance[]?>>();
    static readonly Func<string, object> Adapter =
        AccessTools.DeclaredMethod(ModType("EnemyCardRegistry"), "Get", [typeof(string)]).CreateDelegate<Func<string, object>>();
    static readonly System.Reflection.MethodInfo Counter = AccessTools.Method(ModType("EnemyAmuletAdapter"), "DisplayCounter");
    internal static int? DisplayCounter(BossAmuletSlot slot) => (int?)Counter.Invoke(Adapter(slot.Source.Model), [slot]);

    internal static readonly Func<BossCardInstance, CardModel> PrintedCard =
        AccessTools.DeclaredMethod(ModType("EnemyCardData"), "Native", [typeof(BossCardInstance)]).CreateDelegate<Func<BossCardInstance, CardModel>>();

    internal static bool NewProfession(BossBattleState s) => s.Profession is BossProfession.Forestcraft or BossProfession.Havencraft;
}

public sealed partial class Observation
{
    // The duo's general attack intent includes strikes redirected onto its partner.
    // Reuse the visible hand forecast for all player-facing incoming-damage summaries.
    static bool DuoHandHits(Creature owner, MegaCrit.Sts2.Core.MonsterMoves.Intents.AbstractIntent intent,
        IEnumerable<Creature> targets, out (int Damage, int Repeats)[] hits)
    {
        hits = [];
        if (owner.Monster is not (DownfallHavenBookBoss or DownfallHavenRodeoBoss) ||
            !BossPanelReads.DuoHandIntent.IsInstanceOfType(intent)) return false;
        var boss = (DownfallHavenBoss)owner.Monster;
        var players = targets.Where(c => c.IsPlayer && c.IsAlive).OrderBy(c => c.Player!.NetId).ToArray();
        if (players.Length == 0 || !boss.State.Prepared) return true;
        var viewer = players[0];
        hits = boss.PlannedActions().Where(a => a.SoldierSerial == 0 &&
                a.Kind is BossActionKind.Attack or BossActionKind.EffectDamage or BossActionKind.Distribute &&
                BossPanelReads.Targets(boss, a, players).Contains(viewer))
            .Select(a => (BossPanelReads.Damage(boss, a, viewer), a.Repeats)).ToArray();
        return true;
    }

    void Boss167Header(DownfallCharacterBoss boss, Creature viewer)
    {
        var s = boss.State;
        if (BossPanelReads.NewProfession(s) || s.Amulets.Count != 0)
        {
            _f[13] = boss.Engine.MaximumEnergy(s);
            _f[14] = s.AmuletCapacity;
            _f[17] = s.Amulets.Count;
        }
        if (boss is DownfallHavenWardBoss)
        {
            _y[0] = s.Haven.WardRelicTurn % 2 == 1 ? 1 : 0;
            _y[1] = s.Haven.BothWardRelicsActive ? 1 : 0;
        }
        if (boss is not (DownfallHavenBookBoss or DownfallHavenRodeoBoss)) return;
        var rival = BossPanelReads.Rival((DownfallHavenBoss)boss);
        if (rival == null || viewer.Player == null) return;
        var book = (DownfallHavenBookBoss)(boss is DownfallHavenBookBoss ? boss : rival);
        var progress = BossPanelReads.Hatred(book, viewer.Player);
        _y[2] = 1;
        _y[3] = progress.FacingRodeo == (boss is DownfallHavenRodeoBoss) ? 1 : 0;
        _y[4] = progress.Count;
        _y[5] = progress.LockedRound > 0 && progress.LockedRound == boss.CombatState.RoundNumber ? 1 : 0;
        _y[6] = BossPanelReads.RodeoFirst(book) == (boss is DownfallHavenRodeoBoss) ? 1 : 0;
    }

    // Use only the counters and modifiers rendered by EnemyCardViewModel and its Forest/Duo extensions.
    static (int Sky, int SuperSky, int Damage, int Block, int Flags, int Cost) BossCardView(
        BossBattleState state, BossCardInstance card, bool browse)
    {
        if (!BossPanelReads.NewProfession(state)) return default;
        var vars = BossPanelReads.PrintedCard(card).DynamicVars;
        bool forest = state.Profession == BossProfession.Forestcraft;
        bool dust = state.Archetype == "FO_A3_DUST" && !card.Generated;
        int flags = 0;
        if (forest && card.ForestSwift) flags |= 1;
        if (card.GrantedRetain) flags |= 2;
        if (card.ExhaustRemoved) flags |= 4;
        if (dust && card.Model == "ThestaeAnathemaOfDistortion" && card.CopyIndex == 0) flags |= 8;
        if (dust && card.Model == "SetusMaishaBladerights") flags |= 16;
        if (card.Model == "SpringbloomFairy" && card.ForestReplicationCopy) flags |= 32;
        int cost = browse ? BossCardCatalog.Cost(state, card, 0, allowAlternativeForm: false) : 0;
        return (vars.ContainsKey(SkyBoundVariable.Key) ? card.Skybound + 1 : 0,
            vars.ContainsKey(SuperSkyBoundVariable.Key) ? card.SuperSkybound + 1 : 0,
            forest && vars.ContainsKey("Damage") ? card.ExtraDamage : 0,
            forest && vars.ContainsKey("Block") ? card.ExtraBlock : 0, flags, cost == int.MaxValue ? -1 : cost);
    }

    // On inventory records columns 0–5 retain their old pile counts and upgrade flags.
    void WriteBossCardView((int Sky, int SuperSky, int Damage, int Block, int Flags, int Cost) v)
    {
        _f[8] = v.Cost; _f[9] = v.Sky; _f[10] = v.SuperSky; _f[11] = v.Damage; _f[12] = v.Block;
        for (int i = 0; i < 6; i++) _y[i] = (v.Flags >> i) & 1;
    }

    void Boss167PrintedCard(BossBattleState state, BossCardInstance card, BossAction? play, int owner, int model)
    {
        if (!BossPanelReads.NewProfession(state)) return;
        var view = BossCardView(state, card, false);
        bool burstCard = card.Model is "DepthsOfTheEldTome" or "LyanthothEldTome" or "RodeoAnathemaOfAdjudication"
            || card.SuperEvolved && card.Model == "KandimaSublimeHatred";
        bool deferred = burstCard && !BossPanelReads.BurstAllowed(state);
        bool crystal = play?.CardAtPlay?.PlayedAsAmulet == true;
        if (view == default && !deferred && !crystal) return;
        Begin(); WriteBossCardView(view);
        _f[0] = crystal ? 1 : 0; _f[2] = deferred ? 1 : 0;
        Emit(null, TokenKind.Power, model, Zone.Enemy, owner, 0);
    }

    void Boss167Amulets(DownfallCharacterBoss boss, Creature viewer, int owner, int ownerModel,
        ILookup<int, BossAction> resident, bool showIntents)
    {
        int position = 0;
        foreach (var slot in boss.State.Amulets)
        {
            Begin();
            _f[0] = BossPanelReads.DisplayCounter(slot) ?? -1;
            _f[1] = slot.Source.Upgraded ? 1 : 0; _f[2] = slot.Source.SuperEvolved ? 1 : 0;
            _f[3] = ++position; _f[4] = slot.Countdown ?? -1;
            if (showIntents) BossIntentFeatures(boss, viewer, resident[slot.Source.Serial].ToArray());
            Emit(null, TokenKind.Orb, BossPanelReads.Model(slot.Source.Model), Zone.Enemy, owner, ownerModel);
        }
    }

    void Boss167Intent(BossAction a)
    {
        switch (a.Kind)
        {
            case BossActionKind.AmuletChannel: _y[0]++; break;
            case BossActionKind.AmuletTick: _y[1] += a.Amount; break;
            case BossActionKind.AmuletAct: _y[2]++; _y[7] += a.Amount; break;
            case BossActionKind.AmuletEvoke: _y[3]++; break;
            case BossActionKind.ForestWound: _y[4] += a.Amount; _f[11] = 1; break;
            case BossActionKind.ForestUnkilling: _y[5] += a.Amount; _f[11] = 1; break;
            case BossActionKind.ForestShrink: _y[6] += a.Amount; _f[11] = 1; break;
            case BossActionKind.ForestPower: _f[12] = 1; break;
            case BossActionKind.Heal: _f[18] += a.Amount; break;
            case BossActionKind.CardEffect when a.Mode == 0 && a.Model is "TorrentOfDespair" or "IronfistPriest"
                or "InitiaChiefOrdinationOfficer" or "HimekaHeirToRepose" or "ViraLuminousPrimalKnight":
                _f[17] = Math.Max(_f[17], a.Amount); _f[11] = 1; break;
        }
    }

    void AddSalvationPosition(CardModel card, int owner)
    {
        if (card.Pile is not { } hand) return;
        var cards = hand.Cards;
        var marker = cards.FirstOrDefault(c => c is DownfallDespairSalvation);
        if (marker == null) return;
        int index = 0, boundary = 0;
        for (int i = 0; i < cards.Count; i++)
        {
            if (cards[i] == card) index = i;
            if (cards[i] == marker) boundary = i;
        }
        int offset = index - boundary;
        Begin(); _f[0] = offset; _f[2] = offset < 0 ? 1 : 0; _f[3] = offset > 0 ? 1 : 0;
        Emit(null, TokenKind.Power, Vocab.Id(marker), Zone.Hand, owner, 0);
    }
}
