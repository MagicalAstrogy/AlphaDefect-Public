using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using shadowversebydmod.Scripts.CharBosses;
using System.Reflection;

namespace Sts2Headless;

// The retail panel reads a cloned forecast. Its grouping assigns repeat plays, fusion
// and independently triggered effects to their displayed slots without simulating another turn.
internal static partial class BossPanelReads
{
    static Type ModType(string name) => typeof(DownfallCharacterBoss).Assembly.GetType(
        "shadowversebydmod.Scripts.CharBosses." + name, throwOnError: true)!;
    static readonly Type Panel = ModType("DownfallBossPanel"), Groups = ModType("BossHandIntentGroups");
    static readonly Type HandIntent = ModType("DownfallHandIntent");
    internal static bool IsHandIntent(AbstractIntent intent) => HandIntent.IsInstanceOfType(intent);
    static readonly Func<string, bool, Type> Resolve = AccessTools.DeclaredMethod(Panel, "ResolveType")
        .CreateDelegate<Func<string, bool, Type>>();
    internal static readonly Func<BossBattleState, string, int> RelicCount = AccessTools.DeclaredMethod(Panel, "RelicCount")
        .CreateDelegate<Func<BossBattleState, string, int>>();
    internal static readonly Func<DownfallCharacterBoss, bool, (List<BossAction>, BossBattleState)> Forecast =
        AccessTools.DeclaredMethod(typeof(DownfallCharacterBoss), "Forecast")
            .CreateDelegate<Func<DownfallCharacterBoss, bool, (List<BossAction>, BossBattleState)>>();
    internal static readonly Func<DownfallMysterianGrea, DownfallRuneMysterian?> MysterianLeader =
        AccessTools.PropertyGetter(typeof(DownfallMysterianGrea), "Boss").CreateDelegate<Func<DownfallMysterianGrea, DownfallRuneMysterian?>>();
    internal static readonly Func<Creature, bool> IsInactiveMysterianBody =
        AccessTools.DeclaredMethod(ModType("DownfallMysterianRandomTargetPatch"), "IsInactiveBody")
            .CreateDelegate<Func<Creature, bool>>();
    internal static readonly Func<DownfallCharacterBoss, Creature> DisplayOwner =
        AccessTools.PropertyGetter(typeof(DownfallCharacterBoss), "TurnDamageDisplayOwner").CreateDelegate<Func<DownfallCharacterBoss, Creature>>();
    internal static readonly Func<DownfallCharacterBoss, Creature> CombatActor =
        AccessTools.PropertyGetter(typeof(DownfallCharacterBoss), "CombatActor").CreateDelegate<Func<DownfallCharacterBoss, Creature>>();
    internal static readonly Func<DownfallCharacterBoss, bool> HandIsStunned =
        AccessTools.PropertyGetter(typeof(DownfallCharacterBoss), "HandIsStunned").CreateDelegate<Func<DownfallCharacterBoss, bool>>();
    internal static readonly Func<BossCardInstance, bool> HasAura =
        AccessTools.DeclaredMethod(typeof(BossCardCatalog), "HasAura").CreateDelegate<Func<BossCardInstance, bool>>();
    internal static readonly Func<BossCardInstance, BossAction, BossCardInstance> AtPlay =
        AccessTools.DeclaredMethod(typeof(BossCardInstance), "AtPlay").CreateDelegate<Func<BossCardInstance, BossAction, BossCardInstance>>();
    internal static readonly Func<DownfallCharacterBoss, IEnumerable<BossAction>, Creature, int> TurnDamage =
        AccessTools.DeclaredMethod(ModType("DownfallTurnDamagePreview"), "Calculate")
            .CreateDelegate<Func<DownfallCharacterBoss, IEnumerable<BossAction>, Creature, int>>();
    internal static readonly Func<DownfallCharacterBoss, BossAction, Creature, int> Damage =
        AccessTools.DeclaredMethod(ModType("DownfallIntentMath"), "Damage")
            .CreateDelegate<Func<DownfallCharacterBoss, BossAction, Creature, int>>();
    internal static readonly Func<DownfallCharacterBoss, BossAction, IReadOnlyList<BossAction>, int> Block =
        AccessTools.DeclaredMethod(typeof(DownfallCharacterBoss), "PreviewActionBlock")
            .CreateDelegate<Func<DownfallCharacterBoss, BossAction, IReadOnlyList<BossAction>, int>>();
    internal static readonly Func<IReadOnlyList<BossAction>, ISet<int>, Dictionary<int, BossAction[]>> Preludes =
        AccessTools.DeclaredMethod(Panel, "PreludeGroups")
            .CreateDelegate<Func<IReadOnlyList<BossAction>, ISet<int>, Dictionary<int, BossAction[]>>>();
    static readonly ConstructorInfo CreateGroups = AccessTools.DeclaredConstructor(Groups, [typeof(List<BossAction>), typeof(ISet<int>)]);
    static readonly PropertyInfo Plays = AccessTools.DeclaredProperty(Groups, "Plays"),
        Pending = AccessTools.DeclaredProperty(Groups, "Pending"), Independent = AccessTools.DeclaredProperty(Groups, "Independent");

    internal static (ILookup<int, BossAction>, ILookup<int, BossAction>, ILookup<int, BossAction[]>) Group(
        List<BossAction> actions, ISet<int> pending)
    {
        var groups = CreateGroups.Invoke([actions, pending]);
        return ((ILookup<int, BossAction>)Plays.GetValue(groups)!, (ILookup<int, BossAction>)Pending.GetValue(groups)!,
            (ILookup<int, BossAction[]>)Independent.GetValue(groups)!);
    }

    internal static IEnumerable<BossAction> PlannedDamage(DownfallCharacterBoss boss, Creature target)
    {
        var players = boss.CombatState.Players.Where(p => p.Creature.IsAlive)
            .OrderBy(p => p.NetId).Select(p => p.Creature).ToArray();
        foreach (var action in boss.PlannedActions())
            if (action.SoldierSerial == 0
                && action.Kind is BossActionKind.Attack or BossActionKind.EffectDamage or BossActionKind.Distribute
                && Targets(boss, action, players).Contains(target))
                yield return action;
    }

    internal static int Model(string name, bool card = true)
    {
        var id = ModelDb.GetId(Resolve(name, card));
        return Vocab.Id(id.Category + "." + id.Entry);
    }
}

public sealed partial class Observation
{
    void AddShadowverseBoss(DownfallCharacterBoss boss, int owner, Creature player)
    {
        var state = boss.State;
        int id = Vocab.Id(boss);
        bool stunned = BossPanelReads.HandIsStunned(boss);
        bool auraStun = stunned && state.Hand.Any(BossPanelReads.HasAura);
        Begin();
        _f[0] = state.Energy; _f[1] = state.NormalPoints; _f[2] = state.SuperPoints;
        _f[3] = state.Turn; _f[4] = state.Hand.Count; _f[5] = state.Draw.Count;
        _f[6] = state.Discard.Count; _f[7] = state.Exhaust.Count; _f[8] = state.Rally; _f[9] = state.Earth;
        _f[10] = stunned ? 1 : 0; _f[11] = auraStun ? 1 : 0;
        _f[12] = state.Prepared ? BossPanelReads.TurnDamage(boss, boss.PlannedActions(), player) : 0;
        Boss167Header(boss, player);
        int ownerModel = boss is DownfallHavenBookBoss or DownfallHavenRodeoBoss ? id : 0;
        Emit(null, TokenKind.Option, id, Zone.Enemy, owner, 0);

        foreach (var relic in state.Relics)
        {
            Begin(); _f[0] = BossPanelReads.RelicCount(state, relic);
            _f[1] = relic == state.InactiveRelic ? 1 : 0;
            Emit(null, TokenKind.Relic, BossPanelReads.Model(relic, card: false), Zone.Enemy, owner, ownerModel);
        }
        foreach (var crest in state.Crests)
        {
            Begin(); _f[0] = crest.Countdown; _f[1] = crest.Upgraded ? 1 : 0; _f[2] = crest.SuperEvolved ? 1 : 0;
            Emit(null, TokenKind.Orb, BossPanelReads.Model(crest.Model), Zone.Enemy, owner, ownerModel);
        }
        // The opponent's pile browser reveals card identities. Aggregate duplicates and sort
        // by identity so the draw order, random state and per-instance serials never enter the policy.
        var piles = new[] { state.MasterDeck, state.Draw, state.Discard, state.Exhaust };
        var inventory = piles.SelectMany((pile, i) => pile.Select(c => (Card: c, Pile: i)))
            .GroupBy(x => (x.Card.Model, x.Card.Upgraded, x.Card.SuperEvolved, View: BossCardView(state, x.Card, true)))
            .OrderBy(x => x.Key.Model, StringComparer.Ordinal).ThenBy(x => x.Key.Upgraded).ThenBy(x => x.Key.SuperEvolved).ThenBy(x => x.Key.View);
        foreach (var row in inventory)
        {
            Begin();
            foreach (var copy in row) _f[copy.Pile]++;
            _f[4] = row.Key.Upgraded ? 1 : 0; _f[5] = row.Key.SuperEvolved ? 1 : 0;
            WriteBossCardView(row.Key.View);
            Emit(null, TokenKind.Power, BossPanelReads.Model(row.Key.Model), Zone.Enemy, owner, 0);
        }

        // The visible panel retains its ordinary card layout during a full stun. A mixed
        // Aura hand instead uses the actual restricted queue.
        var (actions, projected) = BossPanelReads.Forecast(boss, stunned && !auraStun);
        actions = BossPanelReads.AmuletOwners(actions);
        var resident = actions.Where(a => a.IntentSource?.AmuletSerial != null)
            .ToLookup(a => a.IntentSource!.AmuletSerial!.Value);
        Boss167Amulets(boss, player, owner, ownerModel, resident, !stunned || auraStun);
        var scheduled = actions.Where(a => a.Kind == BossActionKind.Card).Select(a => a.CardSerial).ToHashSet();
        var shown = state.Hand.Concat(projected.Hand).Select(c => c.Serial).Concat(scheduled).ToHashSet();
        var prelude = BossPanelReads.Preludes(actions, shown);
        var (plays, pending, independent) = BossPanelReads.Group(actions, shown.Except(scheduled).ToHashSet());
        IEnumerable<BossAction> Prelude(int serial) => prelude.Remove(serial, out var batch) ? batch : [];
        int ordinal = 0, position = 0;
        void Card(BossCardInstance card, BossAction? play, IEnumerable<BossAction> effects)
        {
            Begin();
            if (play != null) card = BossPanelReads.AtPlay(card, play);
            int cost = play?.Amount ?? BossCardCatalog.Cost(state, card, state.Energy);
            _f[0] = cost == int.MaxValue ? -1 : cost;
            _f[1] = card.SuperEvolved ? 1 : 0;
            _f[2] = card.Spellboost;
            _f[3] = card.Upgraded ? 1 : 0;
            bool aura = BossPanelReads.HasAura(card);
            bool cardStunned = stunned && !aura;
            _f[4] = play != null && !cardStunned ? 1 : 0; _f[5] = ++ordinal;
            _f[6] = play?.CardAtPlay?.Enhance ?? 0;
            _f[14] = cardStunned ? 1 : 0; _f[15] = aura ? 1 : 0;
            _f[16] = ++position;
            if (!cardStunned) BossIntentFeatures(boss, player, effects.ToArray());
            int model = BossPanelReads.Model(play?.Model ?? card.Model);
            int token = Emit(null, TokenKind.Card, model, Zone.Enemy, owner, ownerModel);
            Boss167PrintedCard(state, card, play, token, model);
        }
        void Effect(BossAction[] batch)
        {
            if (stunned && !auraStun) return;
            if (batch.Any(a => a.IntentSource?.AmuletSerial != null))
                batch = batch.Where(a => a.IntentSource?.AmuletSerial is not int serial ||
                    !state.Amulets.Any(slot => slot.Source.Serial == serial)).ToArray();
            if (batch.Length == 0) return;
            var source = batch[0].IntentSource;
            int effectId = source != null && BossPanelReads.NewProfession(state)
                ? BossPanelReads.Model(source.Model, !source.IsRelic) : id;
            Begin(); _f[0] = -1; _f[16] = ++position;
            BossIntentFeatures(boss, player, batch);
            Emit(null, TokenKind.Option, effectId, Zone.Enemy, owner, ownerModel);
        }
        foreach (var group in Prelude(0).Where(a => a.TriggeredDamage && state.Relics.Contains(a.Model)).GroupBy(a => a.Model))
            Effect(group.ToArray());
        int cursor = 0;
        void Unpaid(BossCardInstance card)
        {
            if (!scheduled.Contains(card.Serial)) Card(card, null, Prelude(card.Serial).Concat(pending[card.Serial]));
        }
        for (int i = 0; i < actions.Count; i++)
        {
            var play = actions[i];
            if (play.Kind != BossActionKind.Card) continue;
            foreach (var batch in independent[i]) Effect(batch);
            int original = state.Hand.FindIndex(cursor, c => c.Serial == play.CardSerial);
            if (original >= 0)
            {
                while (cursor < original) Unpaid(state.Hand[cursor++]);
                cursor++;
            }
            var card = projected.CombatCards.FirstOrDefault(c => c.Serial == play.CardSerial)
                ?? actions.SelectMany(a => BossPanelReads.FusionMaterials(a) ?? []).First(c => c.Serial == play.CardSerial);
            Card(card, play, Prelude(card.Serial).Concat(plays[i]));
        }
        foreach (var card in projected.Hand.Where(c => state.Hand.All(original => original.Serial != c.Serial)))
            Unpaid(card);
        while (cursor < state.Hand.Count) Unpaid(state.Hand[cursor++]);
        foreach (var batch in independent[actions.Count]) Effect(batch);
    }

    void BossIntentFeatures(DownfallCharacterBoss boss, Creature target, BossAction[] actions)
    {
        var rival = boss is DownfallHavenBookBoss or DownfallHavenRodeoBoss ? BossPanelReads.Rival((DownfallHavenBoss)boss)?.Creature : null;
        var party = rival == null ? null : boss.CombatState.Players.Where(p => p.Creature.IsAlive).OrderBy(p => p.NetId).Select(p => p.Creature).ToArray();
        foreach (var a in actions)
        {
            if (BossPanelReads.NewProfession(boss.State) || a.Kind is BossActionKind.AmuletChannel or BossActionKind.AmuletAct or BossActionKind.AmuletTick or BossActionKind.AmuletEvoke)
                Boss167Intent(a);
            if (a.Kind is BossActionKind.Attack or BossActionKind.EffectDamage or BossActionKind.Distribute)
            {
                if (rival != null)
                {
                    var targets = BossPanelReads.Targets(boss, a, party!);
                    if (targets.Contains(rival)) _f[19] += a.Repeats * BossPanelReads.Damage(boss, a, rival);
                    if (!targets.Contains(target)) continue;
                }
                if (a.TargetPlayerId is {} netId && netId != target.Player?.NetId) continue;
                _f[7] += a.Repeats; _f[8] += a.Repeats * BossPanelReads.Damage(boss, a, target);
            }
            if (a.Kind is BossActionKind.Block or BossActionKind.AttackBlock)
            {
                int block = BossPanelReads.Block(boss, a, actions);
                if (rival == null || a.BlockTarget != BossBlockTarget.OtherBoss) _f[9] += block;
                if (rival != null && a.BlockTarget != BossBlockTarget.Self) _x[1] += block;
            }
            if (a.Kind is BossActionKind.Summon or BossActionKind.SummonImari || a.Kind == BossActionKind.YuriusSummon && a.SoldierSerial != 0) _f[10]++;
            if (a.Kind is BossActionKind.Weak or BossActionKind.Vulnerable or BossActionKind.RemoveBlock or BossActionKind.DarkShackles
                or BossActionKind.Frail or BossActionKind.Wither or BossActionKind.OdinDispel or BossActionKind.Gambit
                or BossActionKind.PortalSincerity or BossActionKind.PortalPuppeteer or BossActionKind.PortalDebilitate
                or BossActionKind.PortalGift or BossActionKind.PortalDispel or BossActionKind.PortalBeelzebub)
            {
                if (rival == null) _f[11] = 1;
                else
                {
                    var targets = BossPanelReads.Targets(boss, a, party!);
                    if (targets.Contains(target)) _f[11] = 1;
                    if (targets.Contains(rival)) _x[0] = 1;
                }
            }
            if (a.Kind is BossActionKind.Buff or BossActionKind.Buffer or BossActionKind.TemporaryHealth or BossActionKind.UpdateSoldier
                or BossActionKind.SoldierBuff or BossActionKind.RallyDefence or BossActionKind.Vigor or BossActionKind.NextEnergy
                or BossActionKind.Barricade or BossActionKind.PortalPower or BossActionKind.SelfArtifact) _f[12] = 1;
            if (a.Kind == BossActionKind.YuriusSummon) _f[13] = 1;
        }
    }
}
