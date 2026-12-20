using shadowversebydmod.Scripts.Utils;
using MegaCrit.Sts2.Core.ValueProps;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.Capabilities.Common;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;
using shadowversebydmod.Scripts.Cards.CardCraft.Token;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.Components.Accelerates;
using shadowversebydmod.Scripts.Components.Common;
using shadowversebydmod.Scripts.Crest;
using shadowversebydmod.Scripts.Powers;
using MP = MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public sealed partial class Observation
{
    // Loss due to a power changing current/max HP must never be treated as
    // damage. Keep the part that ignored block separate, per candidate.
    Dictionary<Creature, float>? _direct31;

    static bool CanCrest31<T>(Creature owner) where T : PowerModel =>
        owner.CanReceivePowers && (owner.HasPower<T>() ||
            owner.Powers.Count(p => p is CrestPowerInterface or FaithPowerInterface) < 5);

    static int AllowUnkilling31(Creature owner, Creature foe, CardModel? card, int raw, int applications)
    {
        if (raw <= 0 || applications <= 0 || !foe.IsAlive || !foe.CanReceivePowers) return 0;
        int artifact = Math.Max(0, foe.GetPowerAmount<MP.ArtifactPower>());
        if (applications <= artifact) return 0;
        if (artifact == 0) return AppliedPower30<UnkillingPower>(owner, foe, raw, card);
        // Earlier attempts use up Artifact. Recompute this attempt without
        // the spent listener, never decrementing the real power.
        var cs = foe.CombatState!;
        var power = ModelDb.Power<UnkillingPower>();
        decimal amount = Hook.ModifyPowerAmountGiven(cs, power, owner, raw, foe, card, out _);
        foreach (var listener in cs.IterateHookListeners())
            if (listener is not MP.ArtifactPower &&
                listener.TryModifyPowerAmountReceived(power, foe, amount, owner, out var v)) amount = v;
        return Math.Max(0, (int)amount);
    }

    static int PrintedUnkilling31(CardModel c) => c is ThestaeAnathemaOfDistortion
        ? c.DynamicVars.Damage.IntValue : c.DynamicVars["UnkillingPower"].IntValue;

    // Return the number of HP-decrease events as well as the two amounts.
    static (int hp, int max, int events) Reduction31(Creature owner, Creature foe, CardModel? card, int raw, int applications)
    {
        int per = AllowUnkilling31(owner, foe, card, raw, applications);
        if (per <= 0) return default;
        int effective = applications - Math.Max(0, foe.GetPowerAmount<MP.ArtifactPower>());
        int available = Math.Max(0, foe.CurrentHp - 1);
        int loss = Math.Min(available, per * effective);
        return (loss, Math.Min(Math.Max(0, foe.MaxHp - 1), per * effective), (loss + per - 1) / per);
    }

    static bool HasReduction31(CardModel c) => c is ThestaeAnathemaOfDistortion
        or DevoteeOfUnkilling or IzudiaAnnihilationManifest or KrulleHeirToUnkilling
        or SupplicantOfUnkilling or EradicatingArrow or LilyCrystalianInnocence;

    void RecordReduction31(Creature foe, int hp, int max)
    {
        _cy[4] += hp;
        _cy[5] += max;
        if (hp > 0) (_direct31 ??= new())[foe] = hp;
    }

    // Invoked after actual damage estimates and before relic damage. CF 18
    // and 19 expose *separate* current/max HP reductions. A debuff can
    // enable a real following hit to kill (Lily), but cannot do so itself.
    void ForecastReduction31(CardModel c, Creature? target, Player me, Dictionary<Creature, float> lost,
        ref float dead, ref List<Creature>? killed, ref float riderBlock)
    {
        var cs = me.Creature.CombatState!;
        int plays = PlayCount(c, target);
        int apps = plays;
        if (c is LilyCrystalianInnocence)
        {
            // Only the first combo's reduction is certain before the first hit.
            if (Combo30(c) < 3) return;
            apps = 1;
        }
        if (c is EradicatingArrow)
        {
            // Never inspect CombatTargets RNG. Multiple targets have an
            // unknown split; expose the printed size and repetitions on card.
            var foes = Hittable(cs).Where(x => x.IsAlive).ToArray();
            if (foes.Length != 1) return;
            target = foes[0];
            apps = plays * Combo30(c) + plays * (plays - 1) / 2;
        }
        var owner = me.Creature;
        int block = owner.GetPowerAmount<KrulleHeirToUnkillingPower>();
        if (c is KrulleHeirToUnkilling && CanCrest31<KrulleHeirToUnkillingPower>(owner))
        {
            int x = Math.Max(0, Hook.ModifyXValue(cs, c, me.PlayerCombatState!.Energy));
            if (x > 0) block += AppliedPower30<KrulleHeirToUnkillingPower>(owner, owner, x, c);
        }
        int events = 0;
        int raw = PrintedUnkilling31(c);
        void One(Creature foe)
        {
            var reduction = Reduction31(owner, foe, c, raw, apps);
            RecordReduction31(foe, reduction.hp, reduction.max);
            events += reduction.events;
            if (reduction.hp > 0) lost[foe] = lost.GetValueOrDefault(foe) + reduction.hp;
        }
        if (target != null) One(target);
        else if (c is SupplicantOfUnkilling or KrulleHeirToUnkilling)
            foreach (var foe in Hittable(cs)) One(foe);
        if (events > 0 && block > 0) riderBlock += events * BlockOf(cs, me, block);
        if (c is LilyCrystalianInnocence && target != null && dead == 0 &&
            lost.GetValueOrDefault(target) >= target.CurrentHp && ReviveHp29(target) == 0 &&
            Hook.ShouldDie(cs.RunState, cs, target, out _) && Hook.ShouldCreatureBeRemovedFromCombatAfterDeath(cs, target))
        {
            killed = new() {target};
            dead = 1;
        }
    }

    static int CountFairy31(CardModel c) => c.IsMutable && c.CombatState != null
        ? c.Owner.PlayerCombatState!.Hand.Cards.Count(x => x.GetType() == typeof(Fairy)) : 0;

    static int MadeByAria31(ShadowverseCard c) => c.IsSuperEvolved ? c.DynamicVars["SuperEvolvedFairyCards"].IntValue
        : c.IsUpgraded ? c.DynamicVars["FairyCards"].IntValue : 0;

    static (int attacks, int permanent) GrowthTargets31(PlayerCombatState pcs)
    {
        int n = 0, p = 0;
        foreach (var x in pcs.DrawPile.Cards)
        {
            if (x.Type != CardType.Attack) continue;
            n++;
            if (x.DeckVersion is ShadowverseCard && (x.DynamicVars.ContainsKey("Damage") || x.DynamicVars.ContainsKey("Block"))) p++;
        }
        return (n, p);
    }

    // Power 27..29. Only effects inferable from the source play and
    // the visible action history, plus unordered, public pile totals.
    void MechanicPower31(PowerModel pw, PlayerCombatState pcs)
    {
        switch (pw)
        {
            case ThestaeAnathemaOfDistortionPower:
                _y[5] = (pw.Owner.GetPower<ComboPower>()?.DisplayAmount ?? 0) >= 3 ? 1 : 0;
                (_y[6], _y[7]) = GrowthTargets31(pcs);
                break;
            case WardOfUnkillingPower w:
                _y[5] = 5;
                _y[6] = w.TotalHpLossCapEnabled ? 1 : 0;
                _y[7] = w.TotalHpLossCapEnabled ? Math.Max(0, 20 - w.AccumulatedHpLoss) : 0;
                break;
            case TiaEternalCrystalianPower t:
                _y[5] = t.Shadowversebydmod_TiaEternalCrystalianAddedEveThisTurn ? 0 : 1;
                _y[6] = t.Shadowversebydmod_TiaEternalCrystalianGenerateUpgradedEve ? 1 : 0;
                _y[7] = t.Shadowversebydmod_TiaEternalCrystalianGenerateSuperEvolvedEve ? 1 : 0;
                break;
            case QueenFairiesTitaniaPower q:
                _y[7] = q.GenerateSuperEvolved ? 1 : 0;
                break;
            case RufletPrimevalFairyPower f:
                _y[5] = Math.Max(0, f.Amount - f.TriggersThisTurn);
                _y[7] = f.GeneratesSuperEvolvedFairies ? 1 : 0;
                break;
        }
    }

    // No art counter is negative in the V30 wire format. -1 in card
    // column 22 selects a disjoint mapping for columns 23..27; 28..29
    // remain unchanged. Clones use their own component thresholds.
    void MechanicCard31(ShadowverseCard c, CardModel? from, bool inHand, float hits)
    {
        if (c is ThestaeAnathemaOfDistortion) _f[5] = _f[16] = 0;
        if (_y[0] != 0 || _y[1] != 0 || _y[2] != 0 || _y[3] != 0 || _y[4] != 0 || _y[5] != 0) return;
        var original = from ?? c;
        var pcs = (inHand || from != null) && original.IsMutable && original.CombatState != null
            ? original.Owner.PlayerCombatState : null;
        int next = int.MaxValue, count = 0;
        foreach (var comp in c.Components)
        {
            if (comp is not Combo { HasThreshold: true } cb) continue;
            if (pcs != null && Combo30(original) >= cb.Value) count++;
            else next = Math.Min(next, cb.Value);
        }
        _y[1] = next == int.MaxValue ? 0 : 1 + next;
        _y[2] = count;
        switch (c)
        {
            case ThestaeAnathemaOfDistortion:
                _y[3] = PrintedUnkilling31(c);
                if (!c.IsUpgraded || pcs != null && !CanCrest31<ThestaeAnathemaOfDistortionPower>(c.Owner.Creature)) break;
                _y[4] = 3;
                if (pcs != null)
                {
                    // This play adds one progress plus one extra. The
                    // end-turn crest tests DisplayAmount, not Amount.
                    int now = original.Owner.Creature.GetPower<ComboPower>()?.DisplayAmount ??
                        ComboPower.CountFinishedPlaysThisTurn(original.Owner);
                    _y[1] = 4;
                    _y[2] = now + 2 >= 3 ? 1 : 0;
                    _y[5] = GrowthTargets31(pcs).permanent;
                }
                break;
            case DevoteeOfUnkilling or SupplicantOfUnkilling or IzudiaAnnihilationManifest
                or EradicatingArrow or KrulleHeirToUnkilling or LilyCrystalianInnocence:
                _y[3] = PrintedUnkilling31(c);
                if (c is KrulleHeirToUnkilling && c.IsUpgraded) _y[4] = -c.DynamicVars["StrengthPower"].IntValue;
                if (c is SupplicantOfUnkilling) _y[4] = -c.DynamicVars["StrengthPower"].IntValue * (1 + c.BaseReplayCount);
                if (pcs != null)
                {
                    if (c is EradicatingArrow) _y[5] = Combo30(original);
                    if (c is IzudiaAnnihilationManifest)
                        _y[5] = shadowversebydmod.Scripts.GlobalStates.LimitedProgress.IsConsumed(original) ? 0 : 1;
                }
                break;
            case WardOfUnkilling:
                _y[3] = 5;
                _y[4] = c.IsSuperEvolved ? 20 : 0;
                break;
            case AmatazOriginBlader:
                _y[4] = CountFairy31(original);
                _y[5] = hits;
                break;
            case YuelSocietteDancingDuo or SetusMaishaBladerights:
                _y[5] = hits;
                break;
            case AriaLadyOfTheWoods:
                _y[5] = MadeByAria31(c);
                break;
            case WhirlwindRhinoceroach:
                _y[4] = c.IsUpgraded ? 3 : 2;
                break;
            case NatureCorroded:
                _y[5] = c.DynamicVars.Cards.IntValue;
                break;
            case PrimordialColossus when c.IsSuperEvolved:
                _y[3] = 1;
                _y[4] = c.Components.OfType<Accelerate>().Any(a => a.IsActive) ? 1 : 0;
                if (pcs != null) _y[5] = pcs.DiscardPile.Cards.Count(x => x.Type == CardType.Attack);
                break;
            case MagachiyoBarbedConvict:
                _y[4] = c.DynamicVars["HandCombatStatBonus"].IntValue;
                if (pcs != null) _y[5] = pcs.Hand.Cards.Count(x => x != original && x.Type == CardType.Attack &&
                    x is ShadowverseCard sv && sv.HasRace("Condemned") && BaseCombatStatBonusCapability.CanApply(x));
                break;
            case ThicketOfGnarledHands:
                if (pcs != null) _y[3] = FriendlyCombatPlayCount.CountPriorCompleted(c.Owner) + 1;
                _y[4] = Accelerated31(c) ? 0 : c.DynamicVars["FullDamage"].IntValue;
                _y[5] = Accelerated31(c) ? 1 : 0;
                break;
            case WindFairy or RoloRone or ElfTwinsAssault:
                _y[5] = hits;
                break;
            case CleftDualFencer:
                if (pcs != null) _y[5] = pcs.Hand.Cards.Count(x => x != original && Machina30(x));
                _y[4] = _y[5] >= 3 ? c.DynamicVars.Damage.IntValue : 0;
                break;
            case MechaclawElf or DamianDrillarmBrawler:
                if (pcs != null) _y[5] = MachinaAttackPlayedThisTurn.GetCount(c.Owner);
                break;
            case MiracleOfLove:
                _y[3] = Enhanced31(original, 2) ? 2 : 1;
                _y[4] = c.DynamicVars.Block.IntValue * (count > 0 ? 2 : 1);
                _y[5] = c.DynamicVars.Damage.IntValue * (count > 0 ? 2 : 1);
                break;
            case LadicaTheStoneclaw:
                _y[4] = CountFairy31(original) > 0 ? c.DynamicVars["FairyDamage"].IntValue : 0;
                _y[5] = Tree31(c, original) && count > 0 ? 1 : 0;
                break;
            case VerdiliaCastelleSisters:
                if (pcs != null) _y[5] = SisterTargets31(pcs);
                if (!c.IsSuperEvolved) break;
                _y[4] = pcs == null || CanCrest31<VerdiliaCastelleSistersPower>(c.Owner.Creature) ? 2 : 0;
                break;
        }
        if (_y[1] != 0 || _y[2] != 0 || _y[3] != 0 || _y[4] != 0 || _y[5] != 0) _y[0] = -1;
    }

    static bool Accelerated31(ShadowverseCard c) => c.Components.OfType<Accelerate>().Any(a => a.IsActive);
    static bool Enhanced31(CardModel original, int cost) => original.IsMutable && original.Pile?.Type == PileType.Hand &&
        ShadowverseBridge.GetCardModStates(original, true).Any(v => v.Key == "CARDMOD:ENHANCE_ACTIVE" && v.F0 == cost);

    static bool Tree31(ShadowverseCard c, CardModel original) => c.IsSuperEvolved ||
        original.IsMutable && original.CombatState != null && NaterranTreePower.HasTree(original.Owner);
    static bool Machine31(CardModel c) => c.IsMutable && c.CombatState != null && MachinaAttackPlayedThisTurn.HasPlayed(c.Owner);
    static int Outsiders31(CardModel c) => !c.IsMutable || c.CombatState == null ? 0 :
        c.Owner.PlayerCombatState!.Hand.Cards.Count(x => x != c && !LegacyElfCardPredicates.IsForestcraft(x));
    static int SisterTargets31(PlayerCombatState pcs) =>
        pcs.DrawPile.Cards.Count(x => x is ShadowverseCard { IsSuperEvolved: false } && x.Type == CardType.Attack &&
            x.MaxUpgradeLevel > 0 && x.Rarity != CardRarity.Ancient && !x.EnergyCost.CostsX && x.EnergyCost.Canonical <= 2);

    static int HandAfterDraw31(CardModel original)
    {
        if (!original.IsMutable || original.CombatState is not { } cs) return 0;
        var me = original.Owner;
        var pcs = me.PlayerCombatState!;
        int n = OthersInHand(pcs, original);
        int drawn = CanDraw(cs, me) ? Math.Min(original.DynamicVars.Cards.IntValue,
            pcs.DrawPile.Cards.Count + pcs.DiscardPile.Cards.Count) : 0;
        return n + Math.Min(drawn, Math.Max(0, MaxHandSize(me) - n));
    }

    static float SpringBlock31(CardModel card, Player me, int plays)
    {
        int n = card switch
        {
            AltheniaNurturingBloom or KindlyExecutor or MercifulAttendant or MotherlyForestdweller => card.DynamicVars.Cards.IntValue,
            NurturingEldLance { IsSuperEvolved: true } => card.DynamicVars.Cards.IntValue + (card.IsUpgraded ? 1 : 0),
            _ => 0
        };
        if (n <= 0) return 0;
        // This block comes from the newly created token. Its source has
        // no card play and is not the card which generated the token.
        decimal guard = Hook.ModifyBlock(me.Creature.CombatState!, me.Creature, 3, ValueProp.Move, null, null, out _);
        return n * plays * Math.Max(0, (int)guard);
    }

    // Each arriving copy has one less printed block. Hitting the hand
    // limit prevents its trigger, even though the last copy is retained.
    static (int cards, int attacks, float extraBlock) Congregant31(CardModel c, Player me, int plays)
    {
        int space = Math.Max(0, MaxHandSize(me) - OthersInHand(me.PlayerCombatState!, c));
        int generated = 0, attacks = 0;
        float extra = 0;
        for (int j = 0; j < plays && generated < space; j++)
        {
            int decrement = j > 0 && c is ShadowverseCard { IsSuperEvolved: true } sv && !KeepEvolution30(sv) ? 1 : 0;
            for (int i = 1; generated < space; i++)
            {
                float block = BlockRecalc(c, _ => false, -i - decrement);
                if (i > 1 && block <= 0) break;
                generated++;
                if (generated == space) break;
                extra += Math.Max(0, block);
                attacks++;
            }
        }
        return (generated, attacks, extra);
    }

    static void Copies31(CardModel c, Creature target, Player me, Dictionary<Creature, float>? lost,
        ref float peak, ref float count, ref float total, ref float dead, ref List<Creature>? killed, ref float guard)
    {
        int plays = PlayCount(c, target);
        var result = Congregant31(c, me, plays);
        guard += result.extraBlock;
        if (result.attacks == 0) return;
        var foes = Hittable(me.Creature.CombatState!).Where(f => f.IsAlive).ToList();
        if (foes.Count == 0) return;
        float per = 0;
        foreach (var f in foes)
            per += SeriesDamage30(c, f, c.DynamicVars.Damage.BaseValue, true, spentVigor: true) / foes.Count;
        total += per * result.attacks;
        if (foes.Count != 1 || target != foes[0] || dead > 0 || lost == null) return;
        // Separate attack commands, without reusing already spent Vigor.
        count += (float)result.attacks / plays;
        float first = lost.GetValueOrDefault(target);
        float hp = Math.Min(ShellLeft(target), first + FoeHpLoss(target, c, per, result.attacks,
            Math.Max(0, target.Block - peak * plays)));
        lost[target] = hp;
        peak = Math.Max(peak, per);
        if (hp >= target.CurrentHp && ReviveHp29(target) == 0 &&
            Hook.ShouldDie(target.CombatState!.RunState, target.CombatState!, target, out _) &&
            Hook.ShouldCreatureBeRemovedFromCombatAfterDeath(target.CombatState!, target))
        {
            killed = new() {target};
            dead = 1;
        }
    }
}
