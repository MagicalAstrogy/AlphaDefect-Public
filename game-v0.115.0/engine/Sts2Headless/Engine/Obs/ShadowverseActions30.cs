using System.Reflection;
using shadowversebydmod.Scripts.CharBosses;
using shadowversebydmod.Scripts.Orbs.Amulets.Behavior;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.ValueProps;
using shadowversebydmod.Scripts.Afflictions;
using shadowversebydmod.Scripts.Cards.CardCraft.Abysscraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Havencraft;
using shadowversebydmod.Scripts.Cards.CardCraft.Token;
using shadowversebydmod.Scripts.Orbs.Amulets;
using shadowversebydmod.Scripts.Powers;
using STS2RitsuLib.Models.Capabilities;

namespace Sts2Headless;

public sealed partial class Observation
{
    // One candidate, in native units. Damage columns describe the hit before block.
    // Only confirmed departures may remove a creature's intent from the forecast.
    sealed class ShadowAction30
    {
        public float PerHit, Hits, Total, Block, HpGain;
        public Gain29 Gain;
        public List<Creature>? Gone;
        public Dictionary<Creature, float>? HpLost;

        public void Hit(Creature dealer, Creature target, decimal amount, ValueProp props, CardModel? card = null)
        {
            var cs = target.CombatState!;
            var run = cs.RunState;
            var raw = Hook.ModifyDamage(run, cs, target, dealer, amount, props, card, null,
                ModifyDamageHookType.All, CardPreviewMode.None, out _);
            var damage = Math.Max(0, raw);
            var shown = (float)decimal.Floor(damage);
            PerHit = Math.Max(PerHit, shown);
            Hits = 1;
            Total += shown;
            var block = (target.PetOwner?.Creature ?? target).Block;
            var left = props.HasFlag(ValueProp.Unblockable) ? damage : Math.Max(0, damage - block);
            left = Hook.ModifyHpLost(run, cs, target, left, props, dealer, card, DamagePreviewTiming.Immediate, HpLossHookPhase.BeforeOsty, out _);
            var receiver = Hook.ModifyUnblockedDamageTarget(cs, target, left, props, dealer);
            // Downfall sends resolved overflow through each royal guard in slot order.
            if (receiver != target && receiver.Monster is DownfallMinion && target.Monster is DownfallCharacterBoss boss)
            {
                var guards = boss.LivingSoldiers()
                    .Select(c => (Creature: c, Unit: ((DownfallMinion)c.Monster!).Unit))
                    .Where(g => g.Unit != null && g.Unit.Flags.HasFlag(BossSoldierFlags.Guard)
                        && !g.Unit.Flags.HasFlag(BossSoldierFlags.Ambush))
                    .OrderBy(g => g.Unit!.Slot);
                foreach (var guard in guards)
                {
                    left = Hook.ModifyHpLost(run, cs, guard.Creature, left, props, dealer, card, DamagePreviewTiming.Immediate, HpLossHookPhase.AfterOsty, out _);
                    RecordLoss(guard.Creature, left);
                    left = decimal.Floor(left) - guard.Creature.CurrentHp;
                    if (left <= 0) return;
                    // Death/last-words scripts can change the remaining guard line.
                    if ((Gone?.Contains(guard.Creature) != true) || guard.Unit!.Flags.HasFlag(BossSoldierFlags.Destruction)) return;
                }
                receiver = target;
            }
            var lost = Hook.ModifyHpLost(run, cs, receiver, left, props, dealer, card, DamagePreviewTiming.Immediate, HpLossHookPhase.AfterOsty, out _);
            RecordLoss(receiver, lost);
            if (receiver != target && lost > receiver.CurrentHp)
            {
                var spill = Hook.ModifyHpLost(run, cs, target, decimal.Floor(lost) - receiver.CurrentHp,
                    props, dealer, card, DamagePreviewTiming.Immediate, HpLossHookPhase.AfterOsty, out _);
                RecordLoss(target, spill);
            }
        }

        void RecordLoss(Creature target, decimal loss)
        {
            int lost = (int)Math.Clamp(decimal.Floor(loss), 0, target.CurrentHp);
            if (lost == 0) return;
            (HpLost ??= new())[target] = lost;
            var cs = target.CombatState!;
            if (lost == target.CurrentHp && ReviveHp29(target) == 0
                && Hook.ShouldDie(cs.RunState, cs, target, out _)
                && Hook.ShouldCreatureBeRemovedFromCombatAfterDeath(cs, target))
                (Gone ??= new()).Add(target);
        }
    }

    static int AppliedPower30<T>(Creature from, Creature to, decimal amount, CardModel? card = null) where T : PowerModel
    {
        var cs = to.CombatState!;
        var model = ModelDb.Power<T>();
        var given = Hook.ModifyPowerAmountGiven(cs, model, from, amount, to, card, out _);
        return Math.Max(0, (int)Hook.ModifyPowerAmountReceived(cs, model, to, given, from, out _));
    }

    static readonly Func<CardModel, bool>? BlocksAffliction30 = typeof(DownfallRoyalBoss).Assembly
        .GetType("shadowversebydmod.Scripts.Hooks.AuraAfflictionGuard")
        ?.GetMethod("BlocksAffliction", BindingFlags.NonPublic | BindingFlags.Static)
        ?.CreateDelegate<Func<CardModel, bool>>();

    static Gain29 DownfallPlayGains30(CardModel card, Player me, int plays, List<Creature>? killed)
    {
        if (card.Owner != me || !me.Creature.IsAlive) return default;
        // Earth Digger is consumed by the first play, including when the card is replayed.
        if (card is FranticEscape && me.Creature.HasPower<DownfallEarthDiggerPower>())
            return new Gain29(DownfallEarthDiggerPower.EnergyRefund, DownfallEarthDiggerPower.CardsDrawn, 0);

        if (card.Type != CardType.Attack || card.Affliction is not DownfallSwordPressure
            || BlocksAffliction30?.Invoke(card) != false
            || card.Capability<DownfallCardSourceCapability>()?.Data.BossCombatId is not uint bossId)
            return default;

        foreach (var enemy in me.Creature.CombatState!.Enemies)
        {
            if (enemy.CombatId != bossId || !enemy.IsAlive || enemy.Monster is not DownfallRoyalBoss boss
                || killed?.Contains(enemy) == true)
                continue;
            var state = boss.State;
            if (state.Archetype != "SW_A3_ENHANCE" || !state.PressureWindow || !state.PressurePlayers.Contains(me.NetId))
                return default;

            int cap = BossSpec.Current.Number("PressureTriggerCap", state.Ascension, 1);
            int remaining = Math.Max(0, cap - state.PressureCount.GetValueOrDefault(me.NetId));
            return new Gain29(0, 0, Math.Min(plays, remaining));
        }
        return default;
    }

    // Click effects capture their numbers at channel time. A live source card can
    // subsequently change. Read only the known, visible effect's captured amount.
    const BindingFlags PrivateInstance = BindingFlags.NonPublic | BindingFlags.Instance;
    static readonly FieldInfo? ClickTriggers30 = typeof(CompositeAmuletBehavior).GetField("_clickTriggers", PrivateInstance);
    static readonly FieldInfo? EvokeEffects30 = typeof(CompositeAmuletBehavior).GetField("_evokeEffects", PrivateInstance);
    static readonly FieldInfo? ClickEffects30 = typeof(AmuletClickTrigger).GetField("_effects", PrivateInstance);

    static int? AmuletAmount30(AmuletOrbModel orb, string effectType, string amountField, bool onEvoke = false)
    {
        if (orb.Behavior is not CompositeAmuletBehavior behavior) return null;
        IEnumerable<IAmuletEffect>? effects = null;
        if (onEvoke) effects = EvokeEffects30?.GetValue(behavior) as IEnumerable<IAmuletEffect>;
        else if (ClickTriggers30?.GetValue(behavior) is IReadOnlyList<AmuletClickTrigger> { Count: 1 } triggers)
            effects = ClickEffects30?.GetValue(triggers[0]) as IEnumerable<IAmuletEffect>;
        var effect = effects?.FirstOrDefault(e => e.GetType().Name == effectType);
        return effect?.GetType().GetField(amountField, PrivateInstance)?.GetValue(effect) as int?;
    }

    ShadowAction30? ShadowverseAction30(Choice ch, Player me)
    {
        var owner = me.Creature;
        var cs = owner.CombatState!;
        switch (ch.Kind)
        {
            case ActionKind.RightClickPower when ch.A is Creature actor:
                var power = actor.Powers.Where(p => Vocab.Model(p) == ch.Key).ElementAtOrDefault((int)ch.F1);
                if (power is MinionAttackAction && actor.PetOwner == me && ch.B is Creature foe)
                {
                    var attack = new ShadowAction30();
                    attack.Hit(actor, foe, 0, ValueProp.Move);
                    return attack;
                }
                if (power is HamletOfUnkillingPower && actor == owner && ch.B is Creature target)
                {
                    var reduction = Reduction31(owner, target, null, 9, 1);
                    int lost = reduction.hp;
                    RecordReduction31(target, lost, reduction.max);
                    var unkilling = new ShadowAction30 { HpLost = new() { [target] = lost } };
                    if (lost > 0)
                        foreach (var krulle in owner.GetPowerInstances<KrulleHeirToUnkillingPower>())
                            unkilling.Block += BlockOf(cs, me, krulle.Amount);
                    return unkilling;
                }
                if (power is GodwoodStaffPower && actor == owner && me.PlayerCombatState!.DiscardPile.Cards.Count > 0)
                    return new ShadowAction30 { Gain = new Gain29(0, 0, 1) };
                if (power is TabletOfTribulationsPower && actor == owner)
                    return new ShadowAction30 { Gain = new Gain29(0, 1, 0) };
                break;
            case ActionKind.ClickAmulet when ch.A is AmuletOrbModel orb:
                switch (orb.DisplaySourceCard ?? orb.SourceCard)
                {
                    case TimepieceOfPerfection when AmuletAmount30(orb, "EvokeAndGainBlockEffect", "_block") is int baseBlock:
                        decimal block = Hook.ModifyBlock(cs, owner, baseBlock, ValueProp.Move, null, null, out _);
                        return new ShadowAction30 { Block = Math.Max(0, (int)block) };
                    case DarkhavenGrace when AmuletAmount30(orb, nameof(GainTemporaryHealthAndBuffHandCardEffect), "_tempHealth") is int temp:
                        return new ShadowAction30 { HpGain = AppliedPower30<TemporaryHealthPower>(owner, owner,
                            temp, orb.SourceCard) };
                    case SereneSanctuary when orb.State.Countdown == 1
                        && AmuletAmount30(orb, nameof(DrawCardsEffect), "_amount", onEvoke: true) is int drawn:
                        return new ShadowAction30 { Gain = new Gain29(0, drawn, 0) };
                }
                break;
            case ActionKind.EvolveCard or ActionKind.SuperEvolveCard when ch.A is CardModel card && card.Pile?.Type == PileType.Hand:
                var result = new ShadowAction30();
                if (ch.Kind == ActionKind.SuperEvolveCard && card is NightOfTheLivingDog)
                    result.Gain = new Gain29(0, 0, 3);
                foreach (var heal in owner.GetPowerInstances<MercifulAttendantPower>())
                    result.HpGain += AppliedPower30<TemporaryHealthPower>(owner, owner, heal.Amount);
                var faith = owner.GetPower<SathanidEldLanceFaithPower>();
                var lance = owner.GetPower<SathanidEldLancePower>();
                if (faith != null && lance != null)
                {
                    var amount = SathanidEldLancePower.CalculateDamage(lance.Amount, faith.Amount + 1);
                    foreach (var enemy in cs.HittableEnemies)
                        result.Hit(owner, enemy, amount, ValueProp.Unpowered);
                }
                return result.Hits > 0 || result.HpGain > 0 || result.Gain.Gen > 0 ? result : null;
        }
        return null;
    }
}
