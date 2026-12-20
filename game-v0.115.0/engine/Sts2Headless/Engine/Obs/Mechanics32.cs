using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.ValueProps;
using STS2RitsuLib.Models.Capabilities;
using shadowversebydmod.Scripts.Capabilities.Common;
using shadowversebydmod.Scripts.Cards.CardCraft.Elfin;
using shadowversebydmod.Scripts.Cards.CardCraft.Runecraft;
using shadowversebydmod.Scripts.Cards.CardInterface;
using shadowversebydmod.Scripts.GlobalStates;
using shadowversebydmod.Scripts.Powers;
using shadowversebydmod.Scripts.Utils;
using MP = MegaCrit.Sts2.Core.Models.Powers;

namespace Sts2Headless;

public sealed partial class Observation
{
    // Per frame only. No changes to pile, RNG, cost objects, history, or powers.
    int _uk32;
    bool _izudia32;
    bool _tetra32;

    static bool Unkilling32(CardModel c) => c is ShadowverseCard sc && sc.HasRace("Unkilling");
    static int Gap32(int have, int need) => Math.Max(0, need - have);
    static int Triggers32(int before, int count, int threshold) =>
        Math.Max(0, count - Gap32(before, threshold));
    static bool PlayedIzudia32(Player me) =>
        CombatManager.Instance.History.CardPlaysFinished.Any(e =>
            e.HappenedThisTurn(me.Creature.CombatState!) && e.CardPlay.Card.Owner == me &&
            e.CardPlay.Card.Id.Entry == "SHADOWVERSEBYDMOD_CARD_IZUDIA_ANNIHILATION_MANIFEST");

    // Global 24..29. The active combat count includes Play but never Exhaust.
    // The deck count uses the Unkilling race, not pool membership or card names.
    void Global32(Player me, bool battle)
    {
        _uk32 = 0; _izudia32 = _tetra32 = false;
        if (battle)
        {
            var pcs = me.PlayerCombatState!;
            foreach (var x in pcs.AllCards)
            {
                if (x is TetraLadicaForestBffs && x.Pile?.Type == PileType.Hand) _tetra32 = true;
                if (x.Pile != null && x.Pile.Type != PileType.Exhaust && Unkilling32(x)) _uk32++;
            }
            _izudia32 = PlayedIzudia32(me);
            var prior = GreenwoodGuardianPlayedThisCombat.GetCount(me);
            _y[4] = _izudia32 ? 1 : 0;
            _y[5] = _izudia32 && _uk32 >= 6 ? 1 : 0;
            _y[6] = Gap32(prior, 3);
            _y[7] = Gap32(prior, 6);
        }
        else
        {
            foreach (var x in me.Deck.Cards)
            {
                if (Unkilling32(x)) _uk32++;
                if (x is IzudiaAnnihilationManifest) _y[4]++;
            }
            _y[5] = _uk32 >= 6 ? 1 : 0;
        }
        _y[2] = _uk32;
        _y[3] = Gap32(_uk32, 6);
    }

    void Draft32(Choice ch)
    {
        if (ch.A is not CardModel c || !Unkilling32(c)) return;
        // On a reward or purchase this is the sixth card. Never feed a
        // rank, recommendation, or target probability to the policy.
        _cy[4] = 1;
        if (ch.Kind is ActionKind.PickCardReward or ActionKind.Buy && _uk32 == 5) _cy[5] = 1;
        if (ch.Kind == ActionKind.SelectCard && (_sel?.Info?.PromptKey == "TO_REMOVE" || _sel?.Info?.Intent == Intent33.Remove) && _uk32 == 6)
            _cy[5] = -1;
    }

    static bool ReadyHit32(CardModel source)
    {
        if (!source.IsMutable || source.CombatState == null || source.Owner.PlayerCombatState is not { } pcs)
            return false;
        return PlayedIzudia32(source.Owner) &&
            pcs.AllCards.Count(x => x.Pile != null && x.Pile.Type != PileType.Exhaust && Unkilling32(x)) >= 6;
    }

    const ValueProp Strike32 = ValueProp.Move | ValueProp.Unpowered;
    static float Onslaught32(CardModel c, CardModel original, Creature? target, bool live)
    {
        var normal = c.DynamicVars.Damage.IntValue;
        if (!original.IsMutable || original.CombatState is not { } cs) return normal;
        bool high = ReadyHit32(original);
        float Against(Creature f) => live ? HitDmg(cs, f, original.Owner.Creature,
            high ? f.MaxHp : normal, Strike32, c) : high ? f.MaxHp : normal;
        if (target != null) return Against(target);
        if (!high) return normal;
        // The precise, hook-adjusted value is on each target action.
        float total = 0; int n = 0;
        foreach (var f in Hittable(cs)) if (f.IsAlive) { total += Against(f); n++; }
        return n > 0 ? total / n : normal;
    }

    // Unpowered is still a Move. In Downfall a single-target strike can
    // first hit a guarding follower. Reuse the public overflow calculation
    // for the first strike, with the real card supplied to both hook phases.
    // Do not assume the result of destruction effects or a second bounce.
    static ShadowAction30? GuardedStrike32(CardModel c, Creature f)
    {
        if (f.Monster is not shadowversebydmod.Scripts.CharBosses.DownfallCharacterBoss ||
            c.Owner?.Creature is not { } dealer || f.CombatState is not { } cs) return null;
        int basis = ReadyHit32(c) ? f.MaxHp : c.DynamicVars.Damage.IntValue;
        if (Hook.ModifyUnblockedDamageTarget(cs, f, basis, Strike32, dealer) == f) return null;
        var result = new ShadowAction30();
        result.Hit(dealer, f, basis, Strike32, c);
        return result;
    }

    static float RepeatHit32(CardModel c, Creature f, int replay, float first)
    {
        if (V30 && replay > 0 && c is DeltaCannon delta)
            return SeriesDamage30(c, f, c.DynamicVars.Damage.BaseValue -
                (delta.IsSuperEvolved && !KeepEvolution30(delta) ? 4 : 0), true, spentVigor: true);
        return first;
    }

    static bool Kill32(Creature f) =>
        ReviveHp29(f) == 0 && Hook.ShouldDie(f.CombatState!.RunState, f.CombatState!, f, out _) &&
        Hook.ShouldCreatureBeRemovedFromCombatAfterDeath(f.CombatState!, f);

    // Local costs are recomputed from the true base in native modifier order.
    // ThisTurn survives play. NextPlay survives a turn change, but is consumed
    // once after the physical play, including all its replays. Future global
    // power, combo and hand changes cannot be predicted and are not applied.
    readonly record struct Cost32(int Now, int End, int Again, int Both, int Turn,
        int Stacks, int Pending, bool Free, int WithWorm);
    static Cost32 ReadCost32(CardModel c, CardModel? source = null, int worm = 0)
    {
        int b = c.EnergyCost.GetWithModifiers(CostModifiers.None);
        if (c.EnergyCost.CostsX || b < 0) return new(-1,-1,-1,-1,0,0,0,false,-1);
        var cap = (source ?? c).Capability<NextPlayCostCapability>();
        int pending = cap?.EnergyReduction ?? 0;
        bool free = cap?.IsFreePending == true;
        // Damian loses its one-point super evolution discount on play,
        // independently of both local discounts. Apply remaining modifiers
        // to the restored base rather than adding one after zero clamping.
        int baseAfter = c is DamianDrillarmBrawler { IsSuperEvolved: true } d && !KeepEvolution30(d)
            ? c.EnergyCost.Canonical : b;
        int now = b, end = b, again = baseAfter, both = baseAfter, turn = 0, stacks = 0;
        if (LocalMods?.GetValue(c.EnergyCost) is List<LocalCostModifier> mods)
            foreach (var m in mods)
            {
                bool e = (m.Expiration & LocalCostModifierExpiration.EndOfTurn) != 0;
                bool p = (m.Expiration & LocalCostModifierExpiration.WhenPlayed) != 0;
                now = m.Modify(now);
                if (!e) end = m.Modify(end);
                if (!p) again = m.Modify(again);
                if (!e && !p) both = m.Modify(both);
                if (e && !p && m.Type == LocalCostType.Relative && m.Amount < 0)
                {
                    turn -= m.Amount;
                    stacks++;
                }
            }
        int Keep(int x) => free ? 0 : Math.Max(0, x - pending);
        return new(Keep(now), Keep(end), Math.Max(0, again), Math.Max(0, both),
            turn, stacks, pending, free, Keep(now - Math.Max(0, worm)));
    }

    bool EmitCost32(CardModel c, CardModel? source, Zone zone, int parent)
    {
        if (c is not ShadowverseCard || !c.IsMutable) return false;
        var cost = ReadCost32(c, source);
        if (cost.Now < 0 || cost.Turn == 0 && cost.Pending == 0 && !cost.Free && c is not DamianDrillarmBrawler { IsSuperEvolved: true }) return false;
        // Both deltas can be hidden by zero clamping. Retain the raw
        // magnitudes so even a zero-priced copy tells the two expiries apart.
        if (cost.End != cost.Now || cost.Turn > 0 || cost.Pending > 0 || cost.Free)
        {
            Begin();
            _f[0] = cost.End; _f[2] = cost.Turn; _f[4] = cost.Stacks;
            _f[5] = cost.Pending; _f[6] = cost.Both;
            Emit(null, TokenKind.Power, Vocab.Id("CARDMOD:COST_NEXT_TURN"), zone, parent, 0);
        }
        if (cost.Again != cost.Now || cost.Pending > 0 || cost.Free)
        {
            Begin();
            _f[0] = cost.Again; _f[2] = cost.Pending; _f[4] = cost.Free ? 1 : 0;
            _f[5] = cost.Turn; _f[6] = cost.Both;
            Emit(null, TokenKind.Power, Vocab.Id("CARDMOD:COST_AFTER_PLAY"), zone, parent, 0);
        }
        return true;
    }

    static int CostOnHand32(CardModel c, int local) =>
        local < 0 || c.CombatState is not { } cs ? local :
        Math.Max(0, (int)Hook.ModifyEnergyCostInCombat(cs, c, local));

    static bool ReturnPrompt32(string? key) => key is
        "SHADOWVERSEBYDMOD_CARD_GUARD_OF_THE_MACHINATREE.selectionScreenPrompt" or
        "SHADOWVERSEBYDMOD_CARD_NATURES_GUIDANCE.selectionScreenPrompt" or
        "SHADOWVERSEBYDMOD_CARD_AIRBOUND_BARRAGE.selectionScreenPrompt" or
        "SHADOWVERSEBYDMOD_CARD_THICKET_OF_GNARLED_HANDS.selectionScreenPrompt";

    static bool ReturnDraw32(string? key, CardModel c) =>
        key == "SHADOWVERSEBYDMOD_CARD_NATURES_GUIDANCE.selectionScreenPrompt" ||
        key == "SHADOWVERSEBYDMOD_CARD_GUARD_OF_THE_MACHINATREE.selectionScreenPrompt" && Machina30(c);

    bool ReturnCards32(Choice ch, Player me, out Gain29 gain)
    {
        gain = default;
        if (ch.Kind != ActionKind.SelectCard || ch.A is not CardModel c ||
            c.Pile?.Type != PileType.Discard || !ReturnPrompt32(_sel?.Info?.PromptKey)) return false;
        var pcs = me.PlayerCombatState!;
        int room = MaxHandSize(me) - pcs.Hand.Cards.Count;
        int available = pcs.DrawPile.Cards.Count + pcs.DiscardPile.Cards.Count - 1;
        if (room > 0) gain = new(0, room > 1 && available > 0 && ReturnDraw32(_sel?.Info?.PromptKey, c) ? 1 : 0, 1);
        return true;
    }

    static int Boost32(CardModel c) => Math.Max(0, c.DynamicVars[ShadowverseCard.SpellboostVar].IntValue);
    static int Products32(int n) => (n >= 6 ? 1 : 0) + (n >= 12 ? 1 : 0);
    static int Progress32(CardModel c)
    {
        if (c is ICardPlayProgressExclusion { SuppressesSpellboostProgress: true }) return 0;
        int skill = EncroachRuntime.TriggersSpellboostWhenPlayed(c) &&
            !c.Owner.Creature.HasPower<YuniLittleSagePower>() ? 1 : 0;
        return skill + (c.Capability<PulseCapability>() != null ? 1 : 0);
    }

    // Only previously empty action fields on the relevant prompts. Keep
    // existing option, shop, and right-click fields completely unchanged.
    (float, float, float) Action32(Choice ch, Player me)
    {
        if (ch.A is CardModel c)
        {
            if (_tetra32 && ch.Kind == ActionKind.PlayCard && !ClearsHand(c))
            {
                int ticks = Progress32(c) * PlayCount(c, ch.B as Creature);
                if (ticks > 0)
                {
                    int receivers = 0, delta = 0, packing = 0;
                    foreach (var other in me.PlayerCombatState!.Hand.Cards)
                        if (other != c && other is TetraLadicaForestBffs)
                        {
                            int n = Boost32(other);
                            receivers++;
                            if (n < 6 && n + ticks >= 6) delta++;
                            if (n < 12 && n + ticks >= 12) packing++;
                        }
                    if (receivers != 0) return (ticks, delta, packing);
                }
            }
            if (ch.Kind == ActionKind.SelectCard && _sel?.Info is { } info)
            {
                if (info.Source is RoboticBagworm bag && c.Pile?.Type == PileType.Hand && Machina30(c))
                {
                    var cost = ReadCost32(c, worm: bag.DynamicVars.Energy.IntValue);
                    int after = CostOnHand32(c, cost.WithWorm);
                    return (after, Math.Max(0, CostAll(c) - after), cost.End);
                }
                if (ReturnPrompt32(info.PromptKey) && c.Pile?.Type == PileType.Discard)
                {
                    var cost = ReadCost32(c);
                    return (cost.Now, cost.End, ReturnDraw32(info.PromptKey, c) ? 1 : 0);
                }
                if (info.Source is SendEmPacking give && c.Pile?.Type == PileType.Hand)
                    return (give.DynamicVars["Replay"].IntValue, c.EnergyCost.CostsX ? -1 : CostAll(c), 0);
            }
        }
        return (ch.F0, ch.F1, ch.F2);
    }

    // ExtraBlock is a second GainBlock command. Count completed Guardians
    // BEFORE each replay, apply Dex/Frail to both commands independently.
    static float ExtraGuard32(CardModel c, bool live, bool later)
    {
        int n = c.DynamicVars[GreenwoodGuardian.ExtraBlockVar].IntValue;
        if (!live || c.Owner?.Creature.CombatState == null) return n;
        return BlockRecalc(c, p => later && p is MP.StretchPower, n - c.DynamicVars.Block.IntValue);
    }

    static (float first, float extra) GuardianCommands32(GreenwoodGuardian c, int replay)
    {
        int decay = replay > 0 && c.IsSuperEvolved && !KeepEvolution30(c) ? 2 : 0;
        var basic = BlockRecalc(c, p => replay > 0 && p is MP.StretchPower, -decay);
        return (Math.Max(0, basic), Guardians30(c) + replay >= 3 ? ExtraGuard32(c, true, replay > 0) : 0);
    }

    static float GuardianTotal32(GreenwoodGuardian c, int plays)
    {
        float total = 0;
        for (int i = 0; i < plays; i++)
        {
            var (first, extra) = GuardianCommands32(c, i);
            total += first + extra;
        }
        return total;
    }

    static int Plating32(CardModel c, int plays)
    {
        int n = Triggers32(Guardians30(c), plays, 6);
        if (n == 0 || !c.Owner.Creature.CanReceivePowers) return 0;
        return n * AppliedPower30<MP.PlatingPower>(c.Owner.Creature, c.Owner.Creature, c.DynamicVars["PlatingPower"].IntValue, c);
    }

    // -2 marks new card data. -3 retains both preexisting hand-search
    // counters as well. Both markers have a disjoint projection from C31.
    void Card32(ShadowverseCard c, CardModel? from, bool inHand)
    {
        var original = from ?? c;
        var pcs = original.IsMutable && original.CombatState != null ? original.Owner.PlayerCombatState : null;
        bool live = pcs != null && (inHand || from != null);
        switch (c)
        {
            case SaplingSteward steward:
                StewardCard36(steward, original, pcs, inHand);
                break;
            case RoboticBagworm:
                _y[0] = -2;
                _y[1] = c.DynamicVars.Energy.IntValue;
                if (live)
                    foreach (var x in pcs!.Hand.Cards)
                    {
                        if (x == original || !Machina30(x)) continue;
                        _y[2]++;
                        var cost = ReadCost32(x, worm: (int)_y[1]);
                        if (cost.Now < 0) continue;
                        int after = CostOnHand32(x, cost.WithWorm);
                        if (after < CostAll(x)) _y[3]++;
                        if (cost.Stacks > 0) _y[4]++;
                        if (cost.Pending > 0) _y[5]++;
                        if (CostAll(x) > pcs.Energy && after <= pcs.Energy) _y[6]++;
                        _y[7] = Math.Max(_y[7], CostAll(x) - after);
                    }
                break;
            case IrongliderElf:
                _y[0] = -3;
                _y[1] = c.DynamicVars.Cards.IntValue;
                if (live)
                {
                    int savings = 0;
                    foreach (var x in pcs!.DrawPile.Cards.Concat(pcs.DiscardPile.Cards))
                    {
                        if (!Machina30(x)) continue;
                        if (x.Pile?.Type == PileType.Draw) _y[2]++; else _y[3]++;
                        if (!x.EnergyCost.CostsX && x.EnergyCost.GetWithModifiers(CostModifiers.Local) > 0) savings++;
                    }
                    int total = (int)(_y[2] + _y[3]);
                    int room = Math.Max(0, MaxHandSize(original.Owner) - OthersInHand(pcs, original));
                    _y[4] = Math.Min(total, Math.Min(room, (int)_y[1]));
                    _y[5] = total == 0 ? 0 : savings * _y[4] / total;
                }
                break;
            case GuardOfTheMachinatree or NaturesGuidance when live:
                _y[0] = -3;
                foreach (var x in pcs!.DiscardPile.Cards)
                {
                    if (!DiscardAttackOrPowerReturnHelper.IsCandidate(x)) continue;
                    var cost = ReadCost32(x);
                    if (Machina30(x) && cost.Turn > 0) _y[1]++;
                    if (cost.Pending > 0) _y[2]++;
                    if (cost.Now == 0) _y[3]++;
                    if (cost.Now >= 0 && cost.Now < cost.End) _y[4]++;
                    if ((c is NaturesGuidance || Machina30(x)) && cost.Now == 0) _y[5]++;
                }
                break;
            case IzudiaAnnihilationManifest:
                // C31 y3 and y5 already hold the reduction and limited charge.
                _y[6] = c.IsUpgraded && (!live || !LimitedProgress.IsConsumed(original)) ?
                    (c.IsSuperEvolved ? 3 : 4) : 0;
                _y[7] = _uk32 >= 6 ? 1 : 0;
                break;
            case AnnihilatingOnslaught:
                _y[0] = -2;
                _y[1] = _uk32; _y[2] = Gap32(_uk32, 6);
                _y[3] = _izudia32 ? 1 : 0;
                _y[4] = _uk32 >= 6 && _izudia32 ? 1 : 0;
                _y[5] = c.DynamicVars.Damage.IntValue;
                if (pcs != null)
                {
                    foreach (var f in Hittable(original.Owner.Creature.CombatState!))
                    {
                        if (!f.IsAlive) continue;
                        float pd = Onslaught32(c, original, f, true);
                        _y[6] = Math.Max(_y[6], pd);
                        if (live && (GuardedStrike32(original, f) is { } redirect ?
                            redirect.Gone?.Contains(f) == true :
                            FoeHpLoss(f, c, pd, PlayCount(original, f), f.Block) >= f.CurrentHp && Kill32(f))) _y[7]++;
                    }
                }
                break;
            case GreenwoodGuardian:
                _y[0] = -2;
                int prior = Guardians30(original);
                _y[1] = prior; _y[2] = Gap32(prior, 3); _y[3] = Gap32(prior, 6);
                _y[4] = prior >= 3 ? ExtraGuard32(c, live, false) : 0;
                _y[5] = prior >= 6 ? Plating32(original, 1) : 0;
                _y[6] = prior == 2 ? 1 : 0; _y[7] = prior == 5 ? 1 : 0;
                if (pcs != null) { _f[7] = _y[4]; _f[8] = _y[5]; }
                break;
            case LymagaForestChampion:
                _y[0] = -2;
                int done = Guardians30(original);
                _y[1] = done; _y[2] = Gap32(done, 6);
                _y[6] = c.DynamicVars.Damage.IntValue;
                _y[7] = c.IsSuperEvolved ? 2 : 0;
                if (pcs != null && original is LymagaForestChampion ly)
                {
                    var owner = original.Owner;
                    var cs = owner.Creature.CombatState!;
                    bool pile = ly.Pile?.Type is PileType.Hand or PileType.Draw or PileType.Discard or PileType.Exhaust;
                    bool fresh = ly.LastInvocationTurnStamp != pcs.TurnNumber + 1;
                    int room = Math.Max(0, MaxHandSize(owner) - pcs.Hand.Cards.Count);
                    var enemies = Hittable(cs);
                    bool ok = pile && owner.Creature.IsAlive && !CombatManager.Instance.IsOverOrEnding &&
                              room > 0 && enemies.Count > 0 && done >= 6;
                    // Snapshot of public conditions at a friendly turn boundary.
                    // No peek at next draws or random target, no immediate damage.
                    _y[3] = ok && fresh ? 1 : 0;
                    _y[4] = fresh ? 0 : 1;
                    _y[5] = room;
                    _f[7] = ok ? _y[7] : 0;
                    float sum = 0;
                    if (ok) foreach (var foe in enemies)
                        sum += SeriesDamage30(c, foe, c.DynamicVars.Damage.BaseValue, true);
                    _f[8] = ok ? sum / enemies.Count : 0;
                }
                break;
            case TetraLadicaForestBffs:
                _y[0] = -2;
                int boosts = Boost32(original);
                int level = c.IsSuperEvolved ? 2 : c.IsUpgraded ? 1 : 0;
                _f[7] = boosts; _f[8] = Gap32(boosts, 6);
                _y[1] = Gap32(boosts, 12);
                _y[2] = Products32(boosts);
                _y[3] = 28 + level * 4;
                _y[4] = 1 + level;
                _y[5] = boosts >= 6 ? _y[3] : 0;
                _y[6] = boosts >= 12 ? _y[4] : 0;
                // Conditional face-value damage if the second product goes
                // on the first. Super expires after the first physical hit.
                // No future damage is added to this play's direct damage.
                if (boosts >= 12 && (!live || MaxHandSize(original.Owner) - OthersInHand(pcs!, original) >= 2))
                    _y[7] = _y[3] + _y[4] * (level == 0 ? 28 : 32);
                break;
            case SendEmPacking:
                _y[0] = -2;
                _y[1] = c.DynamicVars["Replay"].IntValue;
                if (live) foreach (var x in pcs!.Hand.Cards)
                    if (x != original && x.BaseReplayCount == 0 && x.GetEnchantedReplayCount() == 0) _y[2]++;
                break;
        }
    }
}
